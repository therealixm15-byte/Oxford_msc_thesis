import numpy as np
import torch
from scipy.optimize import minimize
from src.adaptive_batch_allocation import dhondt_allocation
import optuna
import plotly.graph_objects as go
import wandb
import random
from collections import deque
from omegaconf import OmegaConf


def _rbf_kernel(x1, x2, length_scale, output_std):
    x1 = x1.reshape(-1, 1)
    x2 = x2.reshape(1, -1)
    squared_distance = (x1 - x2).pow(2)

    return (output_std ** 2) * torch.exp(
        -0.5 * squared_distance / (length_scale ** 2)
    )


def _interpolate_prior(query_t, tau, prior):
    """
    Linearly interpolate prior at query_t - tau.
    Positive tau shifts the prior later. Values outside its domain are zero.
    """
    source_t = query_t - tau
    left = torch.floor(source_t).long()
    fraction = source_t - left.to(dtype=source_t.dtype)
    right = left + 1

    left_valid = (left >= 0) & (left < len(prior))
    right_valid = (right >= 0) & (right < len(prior))

    left_values = prior[left.clamp(0, len(prior) - 1)]
    right_values = prior[right.clamp(0, len(prior) - 1)]

    left_values = torch.where(
        left_valid, left_values, torch.zeros_like(left_values)
    )
    right_values = torch.where(
        right_valid, right_values, torch.zeros_like(right_values)
    )

    return (1.0 - fraction) * left_values + fraction * right_values


def _stable_cholesky(matrix):
    """
    Cholesky factorization with escalating numerical jitter.

    Jitter is a numerical stabilizer. Observation noise is configured separately
    through cfg.budget.asctia.NOISE_STD.
    """
    eye = torch.eye(
        matrix.shape[0],
        device=matrix.device,
        dtype=matrix.dtype,
    )
    jitter = 1e-10

    for _ in range(7):
        try:
            return torch.linalg.cholesky(matrix + jitter * eye)
        except RuntimeError:
            jitter *= 10.0

    raise RuntimeError(
        "Cholesky factorization failed after adding numerical jitter. "
        "Check the data and GP settings."
    )


def _select_observations(y_observed, max_fit_points, device, dtype):
    """
    Select all observed points up to max_fit_points; otherwise select the
    latest max_fit_points. Keep their original timestep indices.
    """
    n_observed = len(y_observed)
    start = max(0, n_observed - max_fit_points)

    indices = torch.arange(start, n_observed, device=device)
    values = y_observed[start:n_observed].to(device=device, dtype=dtype)

    return indices, values


def _fit_amplitude_and_tau(
    y_observed,
    prior,
    gp_std,
    gp_length,
    noise_std,
    tau_prior_sd,
    amplitude_prior_sd,
    amplitude_min,
    amplitude_max,
    max_fit_points,
):
    """
    Profile-MAP fit: solve amplitude conditional on tau, then numerically
    optimize tau.
    """
    device = prior.device
    dtype = prior.dtype
    T = len(prior)

    indices, y_fit = _select_observations(
        y_observed,
        max_fit_points,
        device,
        dtype,
    )

    if len(y_fit) == 0:
        return 1.0, 0.0

    x_fit = indices.to(dtype=dtype)

    K = _rbf_kernel(x_fit, x_fit, gp_length, gp_std)
    eye = torch.eye(len(y_fit), device=device, dtype=dtype)
    C = K + (noise_std ** 2) * eye

    L = _stable_cholesky(C)
    C_inv = torch.cholesky_inverse(L)

    C_inv_y = C_inv @ y_fit
    y_C_inv_y = torch.dot(y_fit, C_inv_y)

    prior_peak = int(torch.argmax(prior).item())
    tau_min = -float(prior_peak)
    tau_max = float(T - 1 - prior_peak)
    amplitude_precision = 1.0 / (amplitude_prior_sd ** 2)

    def objective_and_gradient(tau_value):
        tau_tensor = torch.tensor(
            float(tau_value),
            device=device,
            dtype=dtype,
            requires_grad=True,
        )

        shifted_prior = _interpolate_prior(x_fit, tau_tensor, prior)
        C_inv_z = C_inv @ shifted_prior

        z_C_inv_y = torch.dot(shifted_prior, C_inv_y)
        z_C_inv_z = torch.dot(shifted_prior, C_inv_z)

        amplitude = (
            z_C_inv_y + amplitude_precision
        ) / (
            z_C_inv_z + amplitude_precision
        )
        amplitude = torch.clamp(
            amplitude,
            min=amplitude_min,
            max=amplitude_max,
        )

        residual_quadratic = (
            y_C_inv_y
            - 2.0 * amplitude * z_C_inv_y
            + (amplitude ** 2) * z_C_inv_z
        )

        data_term = 0.5 * residual_quadratic
        amplitude_penalty = 0.5 * (
            (amplitude - 1.0) / amplitude_prior_sd
        ) ** 2
        tau_penalty = 0.5 * (tau_tensor / tau_prior_sd) ** 2

        loss = data_term + amplitude_penalty + tau_penalty
        gradient = torch.autograd.grad(loss, tau_tensor)[0]

        return (
            float(loss.detach().cpu()),
            float(gradient.detach().cpu()),
            float(amplitude.detach().cpu()),
        )

    def scipy_objective(x):
        loss, gradient, _ = objective_and_gradient(x[0])
        return loss, np.array([gradient], dtype=float)

    starts = [
        tau_min,
        0.0,
        tau_max,
        0.5 * (tau_min + tau_max),
    ]

    candidates = []

    for start in starts:
        result = minimize(
            scipy_objective,
            x0=np.array([start], dtype=float),
            method="L-BFGS-B",
            jac=True,
            bounds=[(tau_min, tau_max)],
            options={
                "maxiter": 150,
                "ftol": 1e-12,
                "gtol": 1e-8,
                "maxls": 30,
            },
        )

        tau_candidate = float(np.clip(result.x[0], tau_min, tau_max))
        loss, _, amplitude = objective_and_gradient(tau_candidate)
        candidates.append((loss, amplitude, tau_candidate))

    # Include endpoints in case the constrained optimum is at a boundary.
    for tau_candidate in (tau_min, tau_max):
        loss, _, amplitude = objective_and_gradient(tau_candidate)
        candidates.append((loss, amplitude, tau_candidate))

    _, best_amplitude, best_tau = min(candidates, key=lambda item: item[0])

    return float(best_amplitude), float(best_tau)


@torch.no_grad()
def _predict_suffix(
    y_observed,
    prior,
    amplitude,
    tau,
    gp_std,
    gp_length,
    noise_std,
    max_fit_points,
    nonnegative=True,
):
    """Predict only the timesteps after the observed prefix."""
    device = prior.device
    dtype = prior.dtype
    T = len(prior)
    n_observed = len(y_observed)

    if n_observed >= T:
        return torch.empty(0, device=device, dtype=dtype)

    indices, y_fit = _select_observations(
        y_observed,
        max_fit_points,
        device,
        dtype,
    )

    future_indices = torch.arange(n_observed, T, device=device)
    x_fit = indices.to(dtype=dtype)
    x_future = future_indices.to(dtype=dtype)

    if len(y_fit) == 0:
        prediction = amplitude * _interpolate_prior(x_future, tau, prior)
        if nonnegative:
            prediction = torch.clamp(prediction, min=0.0)
        return prediction

    mean_fit = amplitude * _interpolate_prior(x_fit, tau, prior)
    mean_future = amplitude * _interpolate_prior(x_future, tau, prior)

    K_nn = _rbf_kernel(x_fit, x_fit, gp_length, gp_std)
    eye = torch.eye(len(x_fit), device=device, dtype=dtype)
    C = K_nn + (noise_std ** 2) * eye
    L = _stable_cholesky(C)

    residual = (y_fit - mean_fit).unsqueeze(-1)
    alpha = torch.cholesky_solve(residual, L)

    K_future_n = _rbf_kernel(x_future, x_fit, gp_length, gp_std)
    correction = (K_future_n @ alpha).squeeze(-1)

    prediction = mean_future + correction

    if nonnegative:
        prediction = torch.clamp(prediction, min=0.0)

    return prediction



def calibrate_asctia_hyperparameters(
    calibration_curves, 
    cfg,
    device,
    search_bounds = {
        "GP_STD": (0.05, 1.0),
        "GP_LENGTH": (5.0, 100.0),
        "TAU_PRIOR_SD": (10.0, 150.0),
        "AMPLITUDE_PRIOR_SD": (0.1, 1.5),
    },       
    n_trials=50,
):
    """
    Choose ASCTIA GP/prior hyperparameters by leave-one-simulation-out
    MSE forecast on epidemic suffixes.

    Returns:
        None. Updates cfg.budget in-place with the best hyperparameters.
    """
    policy_names = (
        "GP_STD",
        "GP_LENGTH",
        "TAU_PRIOR_SD",
        "AMPLITUDE_PRIOR_SD",
    )

    sim_ids = list(calibration_curves)
    if len(sim_ids) < 2:
        raise ValueError("Need at least two calibration simulations.")

    curves = {
        sim_id: torch.as_tensor(
            calibration_curves[sim_id],
            device=device,
            dtype=torch.get_default_dtype(),
        ).flatten()
        for sim_id in sim_ids
    }

    lengths = {len(curve) for curve in curves.values()}
    refit_every = int(cfg.budget.REFIT_EVERY)
    min_obs = int(cfg.budget.MIN_OBS_FOR_FIT)
    max_fit_points = int(cfg.budget.MAX_FIT_POINTS)
    noise_std = float(cfg.budget.NOISE_STD)
    amplitude_min = float(cfg.budget.AMPLITUDE_MIN)
    amplitude_max = float(cfg.budget.AMPLITUDE_MAX)

    # Build one leave-one-simulation-out median prior per simulation.
    # NaN padding is used to handle curves of different lengths.
    loo_priors = {}

    for held_out_id in sim_ids:
        other_curves = [
            curves[sim_id]
            for sim_id in sim_ids
            if sim_id != held_out_id
        ]
        prior_length = max(len(curve) for curve in other_curves)

        padded = torch.full(
            (len(other_curves), prior_length),
            float("nan"),
            device=device,
            dtype=torch.get_default_dtype(),
        )

        for row, curve in enumerate(other_curves):
            padded[row, :len(curve)] = curve

        loo_priors[held_out_id] = torch.nanmedian(padded, dim=0).values

    def objective(trial):
        params = {
            name: trial.suggest_float(
                name,
                float(search_bounds[name][0]),
                float(search_bounds[name][1]),
                log=True,
            )
            for name in policy_names
        }

        per_simulation_scores = []

        for sim_id in sim_ids:
            curve = curves[sim_id]
            prior = loo_priors[sim_id]

            # Exclude any tail not covered by both this curve and its LOO prior.
            forecast_length = min(len(curve), len(prior))
            curve = curve[:forecast_length]
            prior = prior[:forecast_length]

            prefix_scores = []
            prefix_sizes = [
                local_time + 1
                for local_time in range(0, forecast_length - 1, refit_every)
            ]

            for n_observed in prefix_sizes:
                prefix = curve[:n_observed]

                if n_observed >= min_obs:
                    amplitude, tau = _fit_amplitude_and_tau(
                        y_observed=prefix,
                        prior=prior,
                        gp_std=params["GP_STD"],
                        gp_length=params["GP_LENGTH"],
                        noise_std=noise_std,
                        tau_prior_sd=params["TAU_PRIOR_SD"],
                        amplitude_prior_sd=params["AMPLITUDE_PRIOR_SD"],
                        amplitude_min=amplitude_min,
                        amplitude_max=amplitude_max,
                        max_fit_points=max_fit_points,
                    )
                else:
                    amplitude, tau = 1.0, 0.0

                prediction = _predict_suffix(
                    y_observed=prefix,
                    prior=prior,
                    amplitude=amplitude,
                    tau=tau,
                    gp_std=params["GP_STD"],
                    gp_length=params["GP_LENGTH"],
                    noise_std=noise_std,
                    max_fit_points=max_fit_points,
                    nonnegative=True,
                )

                truth = curve[n_observed:forecast_length]
                prefix_scores.append(
                    torch.mean((prediction - truth) ** 2).item()
                )

            if prefix_scores:
                # Equal weight for each prefix within this simulation.
                per_simulation_scores.append(float(np.mean(prefix_scores)))

        if not per_simulation_scores:
            raise ValueError("No valid forecast suffixes; check curve lengths/refit interval.")

        # Equal weight for each simulation.
        return float(np.mean(per_simulation_scores))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=cfg.seed),
    )
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_params
    for name, value in best_params.items():
        setattr(cfg.budget, name, float(value))

    print(
        "ASCTIA hyperparameters calibrated successfully. "
    )
    for name, value in best_params.items():
        print(f"  {name}: {value:.6g}")



def temporary_calibrate_asctia_hyperparameters(
    calibration_curves,
    cfg,
    device,
    search_bounds={"NOISE_STD": (0.01, 0.5)},
    n_trials=20,
):
    """
    Tune only NOISE_STD by leave-one-simulation-out MSE forecasting.
    All other hyperparameters are read from cfg.budget and held fixed.

    Returns:
        None. Updates cfg.budget.NOISE_STD in-place with the best value.
    """
    policy_names = ("NOISE_STD",)

    sim_ids = list(calibration_curves)
    if len(sim_ids) < 2:
        raise ValueError("Need at least two calibration simulations.")

    curves = {
        sim_id: torch.as_tensor(
            calibration_curves[sim_id],
            device=device,
            dtype=torch.get_default_dtype(),
        ).flatten()
        for sim_id in sim_ids
    }

    refit_every = int(cfg.budget.REFIT_EVERY)
    min_obs = int(cfg.budget.MIN_OBS_FOR_FIT)
    max_fit_points = int(cfg.budget.MAX_FIT_POINTS)

    # Keep all previously tuned hyperparameters fixed.
    gp_std = float(cfg.budget.GP_STD)
    gp_length = float(cfg.budget.GP_LENGTH)
    tau_prior_sd = float(cfg.budget.TAU_PRIOR_SD)
    amplitude_prior_sd = float(cfg.budget.AMPLITUDE_PRIOR_SD)
    amplitude_min = float(cfg.budget.AMPLITUDE_MIN)
    amplitude_max = float(cfg.budget.AMPLITUDE_MAX)

    # Build one leave-one-simulation-out median prior per simulation.
    # NaN padding handles curves of different lengths.
    loo_priors = {}

    for held_out_id in sim_ids:
        other_curves = [
            curves[sim_id]
            for sim_id in sim_ids
            if sim_id != held_out_id
        ]
        prior_length = max(len(curve) for curve in other_curves)

        padded = torch.full(
            (len(other_curves), prior_length),
            float("nan"),
            device=device,
            dtype=torch.get_default_dtype(),
        )

        for row, curve in enumerate(other_curves):
            padded[row, :len(curve)] = curve

        loo_priors[held_out_id] = torch.nanmedian(padded, dim=0).values

    def objective(trial):
        params = {
            name: trial.suggest_float(
                name,
                float(search_bounds[name][0]),
                float(search_bounds[name][1]),
                log=True,
            )
            for name in policy_names
        }

        per_simulation_scores = []

        for sim_id in sim_ids:
            curve = curves[sim_id]
            prior = loo_priors[sim_id]

            # Exclude any tail not covered by both this curve and its LOO prior.
            forecast_length = min(len(curve), len(prior))
            curve = curve[:forecast_length]
            prior = prior[:forecast_length]

            prefix_scores = []
            prefix_sizes = [
                local_time + 1
                for local_time in range(0, forecast_length - 1, refit_every)
            ]

            for n_observed in prefix_sizes:
                prefix = curve[:n_observed]

                if n_observed >= min_obs:
                    amplitude, tau = _fit_amplitude_and_tau(
                        y_observed=prefix,
                        prior=prior,
                        gp_std=gp_std,
                        gp_length=gp_length,
                        noise_std=params["NOISE_STD"],
                        tau_prior_sd=tau_prior_sd,
                        amplitude_prior_sd=amplitude_prior_sd,
                        amplitude_min=amplitude_min,
                        amplitude_max=amplitude_max,
                        max_fit_points=max_fit_points,
                    )
                else:
                    amplitude, tau = 1.0, 0.0

                prediction = _predict_suffix(
                    y_observed=prefix,
                    prior=prior,
                    amplitude=amplitude,
                    tau=tau,
                    gp_std=gp_std,
                    gp_length=gp_length,
                    noise_std=params["NOISE_STD"],
                    max_fit_points=max_fit_points,
                    nonnegative=True,
                )

                truth = curve[n_observed:forecast_length]
                prefix_scores.append(
                    torch.mean((prediction - truth) ** 2).item()
                )

            if prefix_scores:
                # Equal weight for each prefix within this simulation.
                per_simulation_scores.append(float(np.mean(prefix_scores)))

        if not per_simulation_scores:
            raise ValueError(
                "No valid forecast suffixes; check curve lengths/refit interval."
            )

        # Equal weight for each simulation.
        return float(np.mean(per_simulation_scores))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=cfg.seed),
    )
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    for name, value in best_params.items():
        setattr(cfg.budget, name, float(value))

    print("ASCTIA noise standard deviation calibrated successfully.")
    for name, value in best_params.items():
        print(f"  {name}: {value:.6g}")



def asctia_method(
    remaining_budget,
    online_mse_observations,
    prior_mse_curve,
    cfg,
    device,
):
    """
    Return the updated D'Hondt allocation based on the ASCTIA method.

    Args:
        remaining_budget:
            Budget remaining for allocation.
        online_mse_observations:
            Observed MSE values so far, in timestep order.
        prior_mse_curve:
            Prior MSE trajectory. Its length determines the total number of
            timesteps.
        cfg:
            Hydra config
        device:
            PyTorch device

    Returns:
        updated_remaining_budget_allocation:
            List of integers, one for each timestep for the remaining unobserved timesteps, indicating the number of
            nodes to test at that timestep
    """
    prior = torch.as_tensor(prior_mse_curve, device=device)
    if not prior.is_floating_point():
        prior = prior.to(dtype=torch.get_default_dtype())
    prior = prior.flatten()

    y_observed = torch.as_tensor(
        online_mse_observations,
        device=device,
        dtype=prior.dtype,
    ).flatten()

    T = len(prior)
    n_observed = len(y_observed)

    gp_std = float(cfg.budget.GP_STD)
    gp_length = float(cfg.budget.GP_LENGTH)
    noise_std = float(cfg.budget.NOISE_STD)

    tau_prior_sd = float(cfg.budget.TAU_PRIOR_SD)
    amplitude_prior_sd = float(cfg.budget.AMPLITUDE_PRIOR_SD)
    amplitude_min = float(cfg.budget.AMPLITUDE_MIN)
    amplitude_max = float(cfg.budget.AMPLITUDE_MAX)

    min_obs_for_fit = int(cfg.budget.MIN_OBS_FOR_FIT)
    max_fit_points = int(cfg.budget.MAX_FIT_POINTS)

    # Use default template parameters until enough observations are available.
    if n_observed >= min_obs_for_fit and n_observed > 0:
        amplitude_hat, tau_hat = _fit_amplitude_and_tau(
            y_observed=y_observed,
            prior=prior,
            gp_std=gp_std,
            gp_length=gp_length,
            noise_std=noise_std,
            tau_prior_sd=tau_prior_sd,
            amplitude_prior_sd=amplitude_prior_sd,
            amplitude_min=amplitude_min,
            amplitude_max=amplitude_max,
            max_fit_points=max_fit_points,
        )
    else:
        amplitude_hat, tau_hat = 1.0, 0.0

    future_prediction = _predict_suffix(
        y_observed=y_observed,
        prior=prior,
        amplitude=amplitude_hat,
        tau=tau_hat,
        gp_std=gp_std,
        gp_length=gp_length,
        noise_std=noise_std,
        max_fit_points=max_fit_points,
        nonnegative=True,
    )

    expected_length = T - n_observed
    if len(future_prediction) != expected_length:
        raise RuntimeError(
            f"Prediction length {len(future_prediction)} != expected "
            f"suffix length {expected_length}."
        )

    future_prediction_list = future_prediction.detach().cpu().tolist()
    _, updated_remaining_budget_allocation = dhondt_allocation(
                    remaining_budget,
                    parties = list(range(1, len(future_prediction_list) + 1)), 
                    votes=future_prediction_list,
                    max_seats_per_party=cfg.model.model.num_nodes,
                    )

    return updated_remaining_budget_allocation


# def timestep_importance_scores(
#     incidence_predictions,
#     cfg,
#     device
# ):
#     """
#     From predictions of incidence on the entire mobility network on each graph
#     snapshot, compute the incidence curve that will be used to compute the 
#     budget allocation using ASCTIA. This function essentially computes how
#     important each timestep is.

#     Args:
#         incidence_predictions:
#             Predictions of incidence on the entire mobility network on all graph
#             snapshot.
#         cfg:
#             Hydra config
#         device:
#             PyTorch device
#     Returns:
#         incidence_curve:
#             List of floats, one for each timestep, indicating the importance of
#             that timestep.
#     """
#     incidence_curve = []
#     for snapshot in incidence_predictions:
#         # Compute the mean of the absolute incidence across all nodes for this snapshot
#         mean_incidence = torch.mean(torch.abs(snapshot)).item()
#         # Compute the standard deviation of the incidence across all nodes for this snapshot
#         std_incidence = torch.std(snapshot).item()
#         # Combine mean and standard deviation to get a single importance score for this snapshot
#         importance_score = cfg.budget.alpha * mean_incidence + cfg.budget.beta * std_incidence
#         incidence_curve.append(importance_score)
#     return incidence_curve


def timestep_importance_scores(
    incidence_predictions,
    cfg,
    device,
    plot_name=None,
):
    """
    ... (your docstring) ...
        plot_name:
            If given, log a plot of mean(|incidence|) ± one std per timestep
            to wandb under this name. If None, no plot is made.
    """
    incidence_curve = []
    mean_abs_list = []
    std_abs_list = []
    for snapshot in incidence_predictions:
        # Compute the mean of the absolute incidence across all nodes for this snapshot
        mean_incidence = torch.mean(torch.abs(snapshot)).item()
        # Compute the standard deviation of the incidence across all nodes for this snapshot
        std_incidence = torch.std(snapshot).item()
        # Combine mean and standard deviation to get a single importance score for this snapshot
        importance_score = cfg.budget.alpha * mean_incidence + cfg.budget.beta * std_incidence
        incidence_curve.append(importance_score)

        # values for the plot
        mean_abs_list.append(mean_incidence)
        std_abs_list.append(std_incidence)

    if plot_name is not None and cfg.seed == cfg.plot_seed:
        mean_arr = np.asarray(mean_abs_list)
        std_arr = np.asarray(std_abs_list)
        # first prediction corresponds to timestep L, as in the other plots
        timesteps = np.arange(len(mean_arr)) + cfg.dataset.num_lookback_steps

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=np.concatenate([timesteps, timesteps[::-1]]),
            y=np.concatenate([mean_arr + std_arr, (mean_arr - std_arr)[::-1]]),
            fill="toself",
            fillcolor="rgba(99,110,250,0.2)",
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="± 1 std",
        ))
        fig.add_trace(go.Scatter(
            x=timesteps,
            y=mean_arr,
            mode="lines",
            line=dict(color="#636EFA"),
            name="mean(|incidence|)",
            hovertemplate="Timestep: %{x}<br>Mean: %{y:.4f}<extra></extra>",
        ))
        fig.update_layout(
            xaxis_title="Timestep of disease spread",
            yaxis_title="mean(|incidence|) ± 1 std",
            template="plotly_white",
        )
        wandb.log({f"pretrain/timestep_importance/{plot_name}": fig})

    return incidence_curve


def get_norm_stats(cfg, device):
    """
    Read the normalisation statistics stored in cfg.dataset.normalization by preprocessing.
    Returns (mean_x [N, L], std_x [N, L], mean_y [N], std_y [N]) as tensors, or None if the
    data was not normalised (binary output).
    """
    norm = cfg.dataset.get("normalization", None)
    if norm is None:
        return None
    norm = OmegaConf.to_container(norm)
    return tuple(
        torch.tensor(norm[key], dtype=torch.float32, device=device)
        for key in ("mean_x", "std_x", "mean_y", "std_y")
    )



def autoregressive_rollout(model, x_t, edge_index, edge_attr, hidden_states, y_hat,
                           num_future_steps, cfg, device, observe_history=False):
    """
    Feed the model its own predictions to forecast timesteps t+1 ... t+num_future_steps,
    starting from the state after timestep t. Every node is treated as observed at
    every rollout step. Leaves the model, its temporal masks and all random number
    generators exactly as they were.

    Args:
        observe_history:
            If False, the L past lags keep the real observation pattern from deployment,
            and only the new (predicted) lags are fully observed.
            If True, the past lags are also marked fully observed, so the model sees the
            true past values of every node.

    Returns:
        [num_future_steps, N] tensor (CPU) of predictions in normalised y-space.
    """
    norm_stats = get_norm_stats(cfg, device)
    if norm_stats is None:
        raise ValueError("autoregressive_rollout needs normalised data (cfg.dataset.normalization is None).")
    mean_x, std_x, mean_y, std_y = norm_stats
    N, L = x_t.shape
    if num_future_steps <= 0:
        return torch.empty(0, N)

    # ---- save everything the rollout could change ----
    was_training = model.training
    saved_train_masks = [m.clone() for m in model.embed.temporal_train_masks]
    saved_test_masks = [m.clone() for m in model.embed.temporal_test_masks]
    torch_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    np_rng = np.random.get_state()
    py_rng = random.getstate()

    preds = []
    try:
        model.eval()                                       # no dropout
        if observe_history:
            # every node observed in all L past lags as well
            model.embed.temporal_test_masks = deque(
                [torch.ones(N, device=x_t.device) for _ in range(L)], maxlen=L
            )
        else:
            # start from the real observation history of the deployment
            model.embed.make_test_mask_equal_to_train_mask()
        h = None if hidden_states is None else [s.detach().clone() for s in hidden_states]
        x = x_t.detach().clone()
        pred = y_hat.detach().view(-1)                     # prediction of y_t (normalised)
        full_mask = torch.ones(N, dtype=torch.bool, device=x_t.device)   # all nodes observed
        with torch.no_grad():
            for _ in range(num_future_steps):
                raw = pred * std_y + mean_y                       # back to incidence per 100k
                new_col = (raw - mean_x[:, -1]) / std_x[:, -1]    # into input (x) normalisation
                x = torch.cat([x[:, 1:], new_col.unsqueeze(1)], dim=1)
                pred, _, h, _ = model(x, edge_index, edge_attr, h, external_mask=full_mask)
                pred = pred.view(-1)
                preds.append(pred.detach().cpu())
    finally:
        # ---- put everything back exactly as it was ----
        model.embed.temporal_train_masks = deque(saved_train_masks, maxlen=L)
        model.embed.temporal_test_masks = deque(saved_test_masks, maxlen=L)
        torch.set_rng_state(torch_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        np.random.set_state(np_rng)
        random.setstate(py_rng)
        model.train(was_training)

    return torch.stack(preds)