# Dual Control for Exploitation and Exploration (DCEE) on Source-Seeking Task

This project implements Dual Control for Exploitation and Exploration (DCEE) for a source-seeking task. It models a UAV searching for a gas source in a dynamic environment, including environment dynamics, sensor measurements, particle-filter inference, DCEE planning, and result visualization.

## Project Structure

```text
.
|-- main.py                          # Simulation entry point
|-- Environment/                     # Environment, UAV, sensor, and plume model
|-- InferenceEngine/                 # Particle filter, likelihood calculation, and resampling
|-- Planner/                         # DCEE planner, predictor, and objective function
|-- utils.py                         # Visualization for the dynamic environment and search process
|-- utils2.py                        # RMSE performance plotting
|-- dcee_summary_stages.png          # Multi-stage search summary figure
|-- dynamic_environment_timeline.png # Dynamic source and wind timeline
`-- rmse_convergence.png             # RMSE convergence curve
```

## Requirements

Python 3.10 or later is recommended. The project has been checked with Python 3.12.

Install the dependencies:

```powershell
pip install -r requirements.txt
```

## Usage

Run the simulation from the project root:

```powershell
python main.py
```

The simulation runs the DCEE autonomous search process and generates or updates the following output figures:

- `dcee_summary_stages.png`
- `dynamic_environment_timeline.png`
- `rmse_convergence.png`

## Output Examples

The repository includes the current result figures so the simulation behavior can be reviewed directly on GitHub.

## Notes

The root `.gitignore` excludes Python bytecode caches, IDE settings, local virtual environments, build artifacts, and logs. Source code, configuration files, the README, and the current result figures are intended to be committed.
