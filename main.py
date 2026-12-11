#from torch_geometric_temporal.dataset import ChickenpoxDatasetLoader
#from torch_geometric_temporal.signal import temporal_signal_split
import plotly.graph_objects as go
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate, to_absolute_path
import hashlib
import torch.nn as nn
from tqdm import tqdm
import hydra
import torch
import random
import numpy as np
import logging
import copy
import wandb
from src.data_utils.preprocess_raw import convert_simulations_to_dataset

from src.data_utils.simulate_sir import get_multiple_sir_sims
from src.GCN_only import GCN_Model
from src.pre_training import train_surrogate_model, evaluate_surrogate_model
from src.visualization_utils import aggregate_policy_histories_across_seeds, create_policy_comparison_plot, create_policy_results_table_plot, aggregate_uncertainty_histories_across_seeds, create_pretrained_ablation_results_table, create_budget_allocation_plot
from src.data_utils.visualise import generate_outbreak_gifs_for_multiple_simulations
#from src.AL_dep_temporary import AL_deployment
from src.AL_deployment import AL_deployment
import os
from omegaconf import OmegaConf


def get_device(cfg):
    if cfg.device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")

    return torch.device(cfg.device)

@hydra.main(
    version_base=None,
    config_path="configs",
    config_name="default"
)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.data_seed)
    random.seed(cfg.data_seed)
    np.random.seed(cfg.data_seed)
    device = get_device(cfg)

    wandb.init(
        project=cfg.logger.project,
        entity=cfg.logger.entity,
        name=cfg.experiment_name,
        config=OmegaConf.to_container(cfg, resolve=True),
        mode=cfg.logger.wandb_mode  # NOTE: disabled by default
    )
    wandb.define_metric("pretrain/epoch")
    wandb.define_metric("pretrain/*", step_metric="pretrain/epoch")

    wandb.define_metric("deployment/global_update")
    wandb.define_metric(
        "deployment/raw/*",
        step_metric="deployment/global_update",
    )

    # ==================================================================
    # Construct the dataset for the main experiment
    # ==================================================================

    print("Loading dataset...")
    # cache the raw simulations; the file name depends on the dataset config and data seed,
    # so any change to them automatically creates a new cache instead of loading a stale one
    dataset_cfg_str = OmegaConf.to_yaml(cfg.dataset, resolve=True) + f"data_seed: {cfg.data_seed}"
    cache_key = hashlib.md5(dataset_cfg_str.encode()).hexdigest()[:10]
    sims_cache_path = to_absolute_path(
        os.path.join(cfg.simulation_cache.dir, f"sir_sims_{cache_key}.pt")
    )
    if cfg.simulation_cache.use and os.path.exists(sims_cache_path):
        print(f"Loading cached simulations from {sims_cache_path}")
        sir_simulations, populations, edge_index, edge_attr = torch.load(
            sims_cache_path, weights_only=False
        )
    else:
        sir_simulations, populations, edge_index, edge_attr = get_multiple_sir_sims(
            cfg
        )
        if cfg.simulation_cache.use:
            os.makedirs(os.path.dirname(sims_cache_path), exist_ok=True)
            torch.save((sir_simulations, populations, edge_index, edge_attr), sims_cache_path)
            print(f"Saved simulations to {sims_cache_path}")

    # Visualize raw SIR simulations (multiple) as GIFs over the mobility graph
    if cfg.dataset.visualise:
        out_dir = os.path.join("cache", f"outbreaks_{cfg.graph}") if hasattr(cfg, 'graph') else os.path.join("cache", "outbreaks")
        theta_csv_path = cfg.dataset.dataset.mobility_matrix_path
        print(f"Generating outbreak GIFs to: {out_dir}")
        generate_outbreak_gifs_for_multiple_simulations(
            simulations=sir_simulations,
            theta_csv_path=theta_csv_path,
            out_dir=out_dir,
            layout="spring",
            threshold=0.0
        )

    print("Converting simulations to dataset...")
    (
        dataset_train_full,
        dataset_train_ablated,
        sim_ids_train,
        dataset_test_full,
        dataset_test_ablated,
        sim_ids_test,
        dataset_AL_full,
        dataset_AL_ablated,
        sim_ids_AL,
        simulation_params,
    ) = convert_simulations_to_dataset(
        sir_simulations, populations,
        edge_index, edge_attr, cfg
    )

    print("Instantiating model...")
    cfg.model.model.num_nodes = populations.shape[0] # NOTE: fix num_nodes to be consistent to graph info
    cfg.model.model.probability_of_selecting_nodes = (
        cfg.training.active_learning.num_nodes_to_test
        / cfg.model.model.num_nodes
    )

    # ==================================================================
    # Construct datasets for the temporal-ablation experiment
    # ==================================================================

    gcn_only_cfg = copy.deepcopy(cfg)
    # No temporal look-back
    gcn_only_cfg.dataset.num_lookback_steps = 1
    # The GCN-only model receives one timestep
    gcn_only_cfg.model.model.input_dim = 1
    print(
        "Constructing datasets for GCN-only temporal ablation..."
    )
    # (
    #     dataset_train_gcn_only,
    #     _,
    #     sim_ids_train_gcn_only,
    #     dataset_test_gcn_only,
    #     _,
    #     sim_ids_test_gcn_only,
    #     _,
    #     _,
    #     _,
    #     simulation_params_gcn_only,
    # ) = convert_simulations_to_dataset(
    #     sir_simulations,
    #     populations,
    #     edge_index,
    #     edge_attr,
    #     gcn_only_cfg,
    # )

    # ---------------------------------------------------------
    # Run main experiment pipeline for multiple random seeds
    # ---------------------------------------------------------

    # Run multiple seeds for the entire pipeline (pre-training + active learning deployment)
    all_seed_policy_eval_histories = []
    all_seed_uncertainty_histories = []
    # Store pretrained-model test performance across seeds
    all_seed_full_pretrained_mse = []
    all_seed_ablated_pretrained_mse = []
    all_seed_gcn_only_pretrained_mse = []
    # Store pretraining train and eval MSE across seeds
    all_seed_pretraining_histories = []
    # store variable budget allocation across seeds
    all_seed_num_nodes_to_test_lists = []
    for seed_idx in [cfg.seed_to_run]:

        seed = seed_idx
        print()
        print("=" * 70)
        print(
            f"Running experimental seed "
            f"{seed + 1}/{cfg.num_seeds}: {seed}"
        )
        print("=" * 70)
        print()

        # ---------------------------------------------------------
        # Set experimental random seed
        # ---------------------------------------------------------
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        cfg.seed = seed

        # ---------------------------------------------------------
        # Common initial model state for this seed
        # ---------------------------------------------------------
        initial_model = instantiate(
            cfg.model.model,
            device=device,
        ).to(device)

        common_initial_model_state = copy.deepcopy(
            initial_model.state_dict()
        )

        # ---------------------------------------------------------
        # Full model
        # ---------------------------------------------------------
        full_model = instantiate(
            cfg.model.model,
            device=device,
        ).to(device)

        full_model.load_state_dict(
            copy.deepcopy(
                common_initial_model_state
            )
        )

        full_optimizer = torch.optim.AdamW(
            full_model.parameters(),
            lr=1e-3,
            weight_decay=cfg.model.weight_decay,
        )

        full_lr_scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                full_optimizer,
                T_max=cfg.training.pretraining.max_epoch,
                eta_min=1e-4,
            )
        )

        # ---------------------------------------------------------
        # Pretraining
        # ---------------------------------------------------------
        print(
            f"Starting pre-training for seed {seed}..."
        )

        ckpt_cfg = cfg.pretrained_checkpoint
        ckpt_path = to_absolute_path(ckpt_cfg.path)
        # normalisation stats of the current data, used to check that a loaded checkpoint matches the data
        current_normalization = cfg.dataset.get("normalization", None)
        if current_normalization is not None:
            current_normalization = OmegaConf.to_container(current_normalization, resolve=True)

        if ckpt_cfg.load:
            print(f"Loading pre-trained model from {ckpt_path} (skipping pre-training)")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            # make sure the regenerated data is the same data the checkpoint was trained on
            if (ckpt["data_seed"] != cfg.data_seed
                    or ckpt["normalization"] != current_normalization):
                raise ValueError(
                    "Checkpoint was trained on different data (data_seed or normalization stats differ). "
                    "Re-run pre-training with pretrained_checkpoint.load=False."
                )
            full_model.load_state_dict(ckpt["model_state"])
            full_optimizer.load_state_dict(ckpt["optimizer_state"])
            num_nodes_to_test_list = ckpt["num_nodes_to_test_list"]
            inci_num_nodes_to_test_list = ckpt["inci_num_nodes_to_test_list"]
            prior_mse_curve = ckpt["prior_mse_curve"]
            train_loss_history = ckpt["train_loss_history"]
            eval_mse_history = ckpt["eval_mse_history"]
        else:
            full_model, num_nodes_to_test_list, inci_num_nodes_to_test_list, prior_mse_curve, train_loss_history, eval_mse_history = (
                train_surrogate_model(
                    dataset_train_full,
                    sim_ids_train,
                    dataset_test_full,
                    sim_ids_test,
                    full_model,
                    full_optimizer,
                    full_lr_scheduler,
                    simulation_params,
                    cfg,
                    device,
                )
            )
            if ckpt_cfg.save:
                os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                torch.save({
                    "model_state": full_model.state_dict(),
                    "optimizer_state": full_optimizer.state_dict(),
                    "num_nodes_to_test_list": num_nodes_to_test_list,
                    "inci_num_nodes_to_test_list": inci_num_nodes_to_test_list,
                    "prior_mse_curve": prior_mse_curve,
                    "train_loss_history": train_loss_history,
                    "eval_mse_history": eval_mse_history,
                    "data_seed": cfg.data_seed,
                    "normalization": current_normalization,
                }, ckpt_path)
                print(f"Saved pre-trained checkpoint to {ckpt_path}")

        all_seed_pretraining_histories.append({
            "Training Loss": {
                "median": train_loss_history,
            },
            "Evaluation MSE": {
                "median": eval_mse_history,
            },
        })

        all_seed_num_nodes_to_test_lists.append(
            num_nodes_to_test_list
        )

        # Evaluate the pretrained full model on the test set 
        (
            full_pretrained_mse,
            _,
            _,
            _,
        ) = evaluate_surrogate_model(
            dataset_test_full,
            sim_ids_test,
            full_model,
            simulation_params,
            device,
        )

        all_seed_full_pretrained_mse.append(
            float(full_pretrained_mse.item())
        )

        # ---------------------------------------------------------
        # Mobility network ablated model
        # ---------------------------------------------------------

        print(
            f"Starting ablated model training for seed {seed}..."
        )

        
        ablated_model = instantiate(
            cfg.model.model,
            device=device,
        ).to(device)

        ablated_model.load_state_dict(
            copy.deepcopy(
                common_initial_model_state
            )
        )

        ablated_optimizer = torch.optim.AdamW(
            ablated_model.parameters(),
            lr=1e-3,
            weight_decay=cfg.model.weight_decay,
        )

        ablated_pretraining_lr_scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                ablated_optimizer,
                T_max=cfg.training.pretraining.max_epoch,
                eta_min=1e-4,
            )
        )

        # ablated_model, _, _, _, _ = train_surrogate_model(
        #     dataset_train_ablated,
        #     sim_ids_train,
        #     dataset_test_ablated,
        #     sim_ids_test,
        #     ablated_model,
        #     ablated_optimizer,
        #     ablated_pretraining_lr_scheduler,
        #     simulation_params,
        #     cfg,
        #     device,
        # )

        # # evaluate the pretrained ablated model on the test set
        # (
        #     ablated_pretrained_mse,
        #     _,
        #     _,
        #     _,
        # ) = evaluate_surrogate_model(
        #     dataset_test_ablated,
        #     sim_ids_test,
        #     ablated_model,
        #     simulation_params,
        #     device,
        # )

        # all_seed_ablated_pretrained_mse.append(
        #     float(ablated_pretrained_mse.item())
        # )


        # ==================================================================
        # GCN-only temporal ablation
        # ==================================================================

        print(
            f"Starting GCN-only temporal ablation for seed {seed}..."
        )

        gcn_only_model = GCN_Model(
            input_dim=1,
            embed_dim=cfg.model.model.embed_dim,
            gru_hidden_dim=cfg.model.model.gru_hidden_dim,
            gcn_hidden_dim=cfg.model.model.gcn_hidden_dim,
            output_dim=cfg.model.model.output_dim,
            probability_of_selecting_nodes=(
                cfg.model.model.probability_of_selecting_nodes
            ),
            num_nodes=cfg.model.model.num_nodes,
            return_temporal_mask=(
                cfg.model.model.return_temporal_mask
            ),
            device=device,
            dropout=cfg.model.model.dropout,
            num_layers=cfg.model.model.num_layers,
        ).to(device)

        gcn_only_optimizer = torch.optim.AdamW(
            gcn_only_model.parameters(),
            lr=1e-3,
            weight_decay=cfg.model.weight_decay,
        )

        gcn_only_lr_scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                gcn_only_optimizer,
                T_max=(
                    cfg.training.pretraining.max_epoch
                ),
                eta_min=1e-4,
            )
        )

        # gcn_only_model, _, _, _, _ = train_surrogate_model(
        #     dataset_train_gcn_only,
        #     sim_ids_train_gcn_only,
        #     dataset_test_gcn_only,
        #     sim_ids_test_gcn_only,
        #     gcn_only_model,
        #     gcn_only_optimizer,
        #     gcn_only_lr_scheduler,
        #     simulation_params_gcn_only,
        #     gcn_only_cfg,
        #     device,
        #     gcn_only=True,
        # )

        # (
        #     gcn_only_pretrained_mse,
        #     _,
        #     _,
        #     _,
        # ) = evaluate_surrogate_model(
        #     dataset_test_gcn_only,
        #     sim_ids_test_gcn_only,
        #     gcn_only_model,
        #     simulation_params_gcn_only,
        #     device,
        # )


        # gcn_only_pretrained_mse = float(
        #     gcn_only_pretrained_mse.item()
        # )

        # all_seed_gcn_only_pretrained_mse.append(
        #     gcn_only_pretrained_mse
        # )


        # ---------------------------------------------------------
        # Active-learning deployment
        # ---------------------------------------------------------
        # constant learning rate during deployment fine-tuning
        deployment_lr = cfg.training.active_learning.lr
        for opt in (full_optimizer, ablated_optimizer):
            for group in opt.param_groups:
                group["lr"] = deployment_lr

        full_deployment_lr_scheduler = torch.optim.lr_scheduler.ConstantLR(
            full_optimizer, factor=1.0, total_iters=0,
        )
        ablated_deployment_lr_scheduler = torch.optim.lr_scheduler.ConstantLR(
            ablated_optimizer, factor=1.0, total_iters=0,
        )

        # reseed so deployment gets the same random numbers whether pre-training ran or was loaded
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        print(
            f"Starting AL deployment for seed {seed}..."
        )

        policy_eval_histories, uncertainty_histories, policy_sim_eval_losses = AL_deployment(
            dataset_AL_full,
            dataset_AL_ablated,
            sim_ids_AL,
            full_model,
            ablated_model,
            full_optimizer,
            ablated_optimizer,
            full_deployment_lr_scheduler,
            ablated_deployment_lr_scheduler,
            simulation_params,
            num_nodes_to_test_list,
            inci_num_nodes_to_test_list,
            prior_mse_curve,
            cfg,
            device,
        )

        all_seed_policy_eval_histories.append(
            policy_eval_histories
        )

        all_seed_uncertainty_histories.append(
            uncertainty_histories
        )

        # ==========================================================================================================================
        # Plotting all deployment simulation curves for specified policies to assess the usefulness of an adaptive allocation method
        # ==========================================================================================================================

        for policy_name in ("Random_Variable", "True_MSE_Oracle_Variable"):
            simulation_curves = policy_sim_eval_losses.get(policy_name, {})

            if not simulation_curves:
                print(f"No simulation curves found for {policy_name}")
                continue

            simulation_histories = {
                f"Simulation {sim_id}": {
                    "timesteps": list(range(1, len(mse_curve) + 1)),
                    "median": mse_curve,
                    "p25": mse_curve,
                    "p75": mse_curve,
                }
                for sim_id, mse_curve in simulation_curves.items()
            }

            fig = create_policy_comparison_plot(
                simulation_histories,
                metric_name="Next-timestep evaluation MSE",
                lookback_length=cfg.dataset.num_lookback_steps,
                show_quantiles=False,
            )

            wandb.log({
                f"deployment/{policy_name}/simulation_mse_curves": fig
            })

        # # save results for this seed
        # seed_results = {
        #     "policy_eval_histories": policy_eval_histories,
        #     "uncertainty_histories": uncertainty_histories,

        #     "pretraining_histories": {
        #         "Training Loss": {
        #             "median": train_loss_history,
        #         },
        #         "Evaluation MSE": {
        #             "median": eval_mse_history,
        #         },
        #     },

        #     "full_pretrained_mse": float(
        #         full_pretrained_mse.item()
        #     ),

        #     "ablated_pretrained_mse": float(
        #         ablated_pretrained_mse.item()
        #     ),

        #     "gcn_only_pretrained_mse":
        #         gcn_only_pretrained_mse,
        # }

        # torch.save(
        #     seed_results,
        #     (
        #         "/content/drive/MyDrive/"
        #         "MSc_Thesis_Code/DynADS-main/"
        #         f"seed_{seed}_results.pt"
        #     ),
        # )

        # Free GPU memory before next seed
        del full_model
        del ablated_model
        del full_optimizer
        del ablated_optimizer
        del gcn_only_model
        del gcn_only_optimizer

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


    # ==================================================================
    # Variable testing budget allocation across seeds
    # ==================================================================

    budget_array = np.asarray(
        all_seed_num_nodes_to_test_lists,
        dtype=float,
    )

    mean_num_nodes_to_test_list = np.mean(
        budget_array,
        axis=0,
    ).tolist()

    std_num_nodes_to_test_list = np.std(
        budget_array,
        axis=0,
        ddof=1 if budget_array.shape[0] > 1 else 0,
    ).tolist()

    budget_allocation_fig = create_budget_allocation_plot(
            mean_num_nodes_to_test_list,
            std_num_nodes_to_test_list,
            cfg.dataset.num_lookback_steps,
    )

    wandb.log({
        (
            "final_across_seeds/"
            "variable_budget/"
            "budget_allocation"
        ): budget_allocation_fig,
    })
    

    # ==================================================================
    # Pertaining train and eval MSE across seeds of full model
    # ==================================================================

    aggregated_pretraining_histories = (
        aggregate_policy_histories_across_seeds(
            all_seed_pretraining_histories
        )
    )

    train_loss_fig = create_policy_comparison_plot(
        {
            "Training Loss":
                aggregated_pretraining_histories[
                    "Training Loss"
                ]
        },
        metric_name="Training Loss",
        lookback_length=1,
        xaxis_title="Epoch",
    )

    eval_mse_fig = create_policy_comparison_plot(
        {
            "Evaluation MSE":
                aggregated_pretraining_histories[
                    "Evaluation MSE"
                ]
        },
        metric_name="Evaluation MSE",
        lookback_length=1,
        xaxis_title="Epoch",
    )

    wandb.log({
        "final_across_seeds/pretraining/train_loss":
            train_loss_fig,

        "final_across_seeds/pretraining/eval_mse":
            eval_mse_fig,
    })

    # ==================================================================
    # Pretrained full vs ablated model comparison across seeds
    # ==================================================================

    # mean_full_pretrained_mse = float(
    #     np.mean(all_seed_full_pretrained_mse)
    # )

    # mean_ablated_pretrained_mse = float(
    #     np.mean(all_seed_ablated_pretrained_mse)
    # )

    # mean_gcn_only_pretrained_mse = float(
    #         np.mean(
    #             all_seed_gcn_only_pretrained_mse
    #         )
    #     )

    # pretrained_ablation_table_fig = (
    #     create_pretrained_ablation_results_table(
    #         full_model_mse=mean_full_pretrained_mse,
    #         ablated_model_mse=mean_ablated_pretrained_mse,
    #         gcn_only_model_mse=mean_gcn_only_pretrained_mse,
    #     )
    # )

    # wandb.log({
    #     (
    #         "final_across_seeds/"
    #         "pretrained_ablation/"
    #         "results_table"
    #     ): pretrained_ablation_table_fig,
    # })

    # ==================================================================
    # Create final across-seed figures and tables
    # ==================================================================

    # aggregate policy evaluation histories across seeds for final analysis and visualization
    aggregated_policy_eval_histories = (
        aggregate_policy_histories_across_seeds(
            all_seed_policy_eval_histories
        )
    )

    aggregated_uncertainty_histories = (
        aggregate_uncertainty_histories_across_seeds(
            all_seed_uncertainty_histories
        )
    )


    # ------------------------------------------------------------------
    # Identify fixed-budget, variable-budget, and paired policies
    # ------------------------------------------------------------------
    fixed_policy_names = [
        policy_name
        for policy_name in aggregated_policy_eval_histories
        if (
            policy_name != "No_Fine_Tuning"
            and not policy_name.endswith("_Variable")
            and not policy_name.endswith("_ASCTIA")
            and not policy_name.endswith("_Inci")
        )
    ]

    variable_policy_names = [
        policy_name
        for policy_name in aggregated_policy_eval_histories
        if policy_name.endswith("_Variable")
    ]

    adaptive_policy_names = [
        policy_name
        for policy_name in aggregated_policy_eval_histories
        if policy_name.endswith("_ASCTIA")
    ]

    paired_policy_names = [
        policy_name
        for policy_name in fixed_policy_names
        if (
            f"{policy_name}_Variable"
            in aggregated_policy_eval_histories
        )
    ]


    # ==================================================================
    # FIXED-BUDGET POLICIES + PRETRAINED MODEL
    # ==================================================================
    if fixed_policy_names:

        fixed_budget_histories = {
            "No_Fine_Tuning":
                aggregated_policy_eval_histories[
                    "No_Fine_Tuning"
                ]
        }

        for policy_name in fixed_policy_names:
            fixed_budget_histories[
                policy_name
            ] = aggregated_policy_eval_histories[
                policy_name
            ]

        fixed_budget_comparison_fig = (
            create_policy_comparison_plot(
                fixed_budget_histories,
                metric_name="Next-timestep evaluation MSE",
                lookback_length=(
                    cfg.dataset.num_lookback_steps
                ),
            )
        )

        fixed_budget_results_table_fig = (
            create_policy_results_table_plot(
                policy_eval_histories=(
                    fixed_budget_histories
                ),
                max_timestep=(
                    cfg.dataset.SIR.max_T
                ),
                lookback_length=(
                    cfg.dataset.num_lookback_steps
                ),
                timestep_spacing=50,
            )
        )

        wandb.log({
            (
                "final_across_seeds/"
                "fixed_budget/"
                "policy_comparison/eval_mse"
            ): fixed_budget_comparison_fig,

            (
                "final_across_seeds/"
                "fixed_budget/"
                "results_table"
            ): fixed_budget_results_table_fig,
        })


    # ==================================================================
    # VARIABLE-BUDGET POLICIES + PRETRAINED MODEL
    # ==================================================================
    if variable_policy_names:

        variable_budget_histories = {
            "No_Fine_Tuning":
                aggregated_policy_eval_histories[
                    "No_Fine_Tuning"
                ]
        }

        for policy_name in variable_policy_names:
            variable_budget_histories[
                policy_name
            ] = aggregated_policy_eval_histories[
                policy_name
            ]

        variable_budget_comparison_fig = (
            create_policy_comparison_plot(
                variable_budget_histories,
                metric_name="Next-timestep evaluation MSE",
                lookback_length=(
                    cfg.dataset.num_lookback_steps
                ),
            )
        )

        variable_budget_results_table_fig = (
            create_policy_results_table_plot(
                policy_eval_histories=(
                    variable_budget_histories
                ),
                max_timestep=(
                    cfg.dataset.SIR.max_T
                ),
                lookback_length=(
                    cfg.dataset.num_lookback_steps
                ),
                timestep_spacing=50,
            )
        )

        wandb.log({
            (
                "final_across_seeds/"
                "variable_budget/"
                "policy_comparison/eval_mse"
            ): variable_budget_comparison_fig,

            (
                "final_across_seeds/"
                "variable_budget/"
                "results_table"
            ): variable_budget_results_table_fig,
        })


    # ==================================================================
    # ADAPTIVE POLICIES (ASCTIA) + PRETRAINED MODEL
    # ==================================================================
    if adaptive_policy_names:
        adaptive_policy_histories = {
            "No_Fine_Tuning": aggregated_policy_eval_histories["No_Fine_Tuning"],
            **{
                name: aggregated_policy_eval_histories[name]
                for name in adaptive_policy_names
            },
        }

        adaptive_comparison_fig = create_policy_comparison_plot(
            adaptive_policy_histories,
            metric_name="Next-timestep evaluation MSE",
            lookback_length=cfg.dataset.num_lookback_steps,
        )

        wandb.log({
            "final_across_seeds/adaptive/"
            "policy_comparison/eval_mse": adaptive_comparison_fig,
        })


    # ==================================================================
    # VARIABLE + ADAPTIVE (ASCTIA) POLICIES ONLY
    # ==================================================================
    variable_and_adaptive_policy_names = (
        variable_policy_names + adaptive_policy_names
    )

    if variable_and_adaptive_policy_names:
        variable_and_adaptive_histories = {
            name: aggregated_policy_eval_histories[name]
            for name in variable_and_adaptive_policy_names
        }

        variable_and_adaptive_comparison_fig = create_policy_comparison_plot(
            variable_and_adaptive_histories,
            metric_name="Next-timestep evaluation MSE",
            lookback_length=cfg.dataset.num_lookback_steps,
        )

        wandb.log({
            "final_across_seeds/variable_and_adaptive/"
            "policy_comparison/eval_mse":
                variable_and_adaptive_comparison_fig,
        })


    # ==================================================================
    # FIXED VS VARIABLE VS ASCTIA VS Inci FOR EACH POLICY
    # ==================================================================
    for policy_name in paired_policy_names:
        variable_name = f"{policy_name}_Variable"
        adaptive_name = f"{policy_name}_ASCTIA"
        inci_name = f"{policy_name}_Inci"

        comparison_histories = {
            "No_Fine_Tuning":
                aggregated_policy_eval_histories["No_Fine_Tuning"],
            policy_name:
                aggregated_policy_eval_histories[policy_name],
            variable_name:
                aggregated_policy_eval_histories[variable_name],
        }

        # Add the ASCTIA version when this policy has one.
        if adaptive_name in aggregated_policy_eval_histories:
            comparison_histories[adaptive_name] = (
                aggregated_policy_eval_histories[adaptive_name]
            )

        # Add the incidence-based version when this policy has one.
        if inci_name in aggregated_policy_eval_histories:
            comparison_histories[inci_name] = (
                aggregated_policy_eval_histories[inci_name]
            )

        color_overrides = {
            "No_Fine_Tuning": "#636EFA",
            policy_name: "#EF553B",
            variable_name: "#00CC96",
        }

        if adaptive_name in comparison_histories:
            color_overrides[adaptive_name] = "#AB63FA"

        if inci_name in comparison_histories:
            color_overrides[inci_name] = "#FFA15A"

        comparison_fig = create_policy_comparison_plot(
            comparison_histories,
            metric_name="Next-timestep evaluation MSE",
            lookback_length=cfg.dataset.num_lookback_steps,
            color_overrides=color_overrides,
        )

        comparison_table_fig = create_policy_results_table_plot(
            policy_eval_histories=comparison_histories,
            max_timestep=cfg.dataset.SIR.max_T,
            lookback_length=cfg.dataset.num_lookback_steps,
            timestep_spacing=50,
        )

        wandb.log({
            (
                "final_across_seeds/"
                f"fixed_vs_variable_vs_adaptive/"
                f"{policy_name}/eval_mse"
            ): comparison_fig,

            (
                "final_across_seeds/"
                f"fixed_vs_variable_vs_adaptive/"
                f"{policy_name}/results_table"
            ): comparison_table_fig,
        })

   
    # ==================================================================
    # Quality of uncertainty quantification plots
    # ==================================================================
    for (
        metric_key,
        metric_history,
    ) in aggregated_uncertainty_histories.items():

        policy_name = (
            metric_history["policy_name"]
        )

        metric_name = (
            metric_history["metric_name"]
        )

        uncertainty_fig = (
            create_policy_comparison_plot(
                {
                    policy_name:
                        metric_history
                },
                metric_name=metric_name,
                lookback_length=(
                    cfg.dataset.num_lookback_steps
                ),
                show_quantiles=True,
            )
        )

        wandb.log({
            (
                "final_across_seeds/"
                "uncertainty_metrics/"
                f"{policy_name}/"
                f"{metric_name}"
            ): uncertainty_fig,
        })



if __name__ == '__main__':
    main()
