from pathlib import Path
import arviz as az
import gc

# Project root
ROOT = Path(__file__).resolve().parents[2]

# Directory containing the estimated models
MODEL_DIR = ROOT / "outputs" / "model"

# HDI probability
HDI_PROB = 0.95

# Find all saved posterior distributions
posterior_files = sorted(MODEL_DIR.rglob("posterior.nc"))

print(f"Found {len(posterior_files)} posterior files.\n")

for posterior_path in posterior_files:

    print(f"Processing: {posterior_path.relative_to(ROOT)}")

    # Output paths
    output_path = (
        posterior_path.parent / "parameter_summary_95.csv"
    )

    mu_output_path = (
        posterior_path.parent / "node_intercepts_95.csv"
    )

    # Identify node-specific intercept models
    is_node_model = "node_effects" in posterior_path.parts

    # Skip models whose summaries are already available
    if output_path.exists() and (
        not is_node_model or mu_output_path.exists()
    ):
        print("Summaries already available. Skipping.\n")
        continue

    idata = None

    try:

        # Load the existing posterior draws
        idata = az.from_netcdf(posterior_path)

        # --------------------------------------------------
        # 1. Model parameter summaries
        # --------------------------------------------------

        if not output_path.exists():

            # Select parameters, excluding large latent variables
            var_names = [
                name
                for name, variable in idata.posterior.data_vars.items()
                if variable.size // (
                    idata.posterior.sizes["chain"]
                    * idata.posterior.sizes["draw"]
                ) <= 100
            ]

            # Compute posterior summaries with 95% HDIs
            summary = az.summary(
                idata,
                var_names=var_names,
                hdi_prob=HDI_PROB,
                round_to=6
            )

            # Save parameter summaries
            summary.to_csv(output_path)

            print(f"Saved: {output_path.relative_to(ROOT)}")

        else:
            print("Parameter summary already available.")

        # --------------------------------------------------
        # 2. Individual node-specific intercept summaries
        # --------------------------------------------------

        if "mu_node" in idata.posterior.data_vars:

            print("Node-specific intercepts detected.")

            if not mu_output_path.exists():

                # Compute 95% HDIs for individual random intercepts
                summary_mu = az.summary(
                    idata,
                    var_names=["mu_node"],
                    hdi_prob=HDI_PROB,
                    round_to=6
                )

                # Save individual random intercept summaries
                summary_mu.to_csv(mu_output_path)

                print(f"Saved: {mu_output_path.relative_to(ROOT)}")
                print(f"Number of node intercepts: {len(summary_mu)}")

            else:
                print("Node intercept summary already available.")

        elif is_node_model:

            print("WARNING: 'mu_node' not found in posterior.")
            print("Available posterior variables:")
            print(list(idata.posterior.data_vars))

        print()

    except Exception as exc:

        print(f"Error: {exc}\n")

    finally:

        # Close datasets and release memory
        if idata is not None:

            for group in idata.groups():
                getattr(idata, group).close()

            del idata

        gc.collect()

print("Processing completed.")