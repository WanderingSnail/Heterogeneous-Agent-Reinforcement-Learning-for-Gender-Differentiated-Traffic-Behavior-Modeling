# Run experiments for Gender Transport Environment
# Tests three algorithms: MAPPO, HAPPO (random), HAPPO (fixed order)
# All use optimal parameters: lr=0.0005, gamma=0.99, clip_param=0.2

Write-Host "============================================================"
Write-Host "Gender Transport Environment - Algorithm Comparison"
Write-Host "============================================================"
Write-Host ""
Write-Host "Testing algorithms and update orders:"
Write-Host "  1. MAPPO (Multi-Agent PPO with parameter sharing)"
Write-Host "  2. HAPPO Random (Heterogeneous-Agent PPO, random order)"
Write-Host "  3. HAPPO Male->Female (Fixed order: Male agents update first)"
Write-Host "  4. HAPPO Female->Male (Fixed order: Female agents update first)"
Write-Host ""
Write-Host "All experiments use optimal parameters:"
Write-Host "  - Learning Rate: 0.0005"
Write-Host "  - Discount Factor (gamma): 0.99"
Write-Host "  - Clip Parameter: 0.2"
Write-Host ""
Write-Host "============================================================"
Write-Host ""

# Activate conda environment
Write-Host "Activating conda environment..."
conda activate harl

if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Failed to activate conda environment 'harl'"
    exit 1
}

# Change to Paper directory
Set-Location $PSScriptRoot\..
$PaperDir = Get-Location
Write-Host "Working directory: $PaperDir"
Write-Host ""

# Experiments configuration
$experiments = @(
    @{
        Name = "MAPPO"
        Config = "configs\gender_transport_mappo.yaml"
        Algo = "mappo"
        Description = "Multi-Agent PPO (parameter sharing)"
    },
    @{
        Name = "HAPPO Random"
        Config = "configs\gender_transport_happo_random.yaml"
        Algo = "happo"
        Description = "Heterogeneous-Agent PPO (random update order)"
    },
    @{
        Name = "HAPPO Male->Female"
        Config = "configs\gender_transport_happo_fixed.yaml"
        Algo = "happo"
        Description = "Heterogeneous-Agent PPO (fixed order: Male→Female)"
    },
    @{
        Name = "HAPPO Female->Male"
        Config = "configs\gender_transport_happo_female_first.yaml"
        Algo = "happo"
        Description = "Heterogeneous-Agent PPO (fixed order: Female→Male)"
    }
)

# Run each experiment
foreach ($exp in $experiments) {
    Write-Host "============================================================"
    Write-Host "Starting experiment: $($exp.Name)"
    Write-Host "Description: $($exp.Description)"
    Write-Host "Config: $($exp.Config)"
    Write-Host "============================================================"
    Write-Host ""
    
    $startTime = Get-Date
    
    # Run training
    python scripts\train.py `
        --config $exp.Config `
        --env pettingzoo_mpe `
        --algo $exp.Algo
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "ERROR: Experiment '$($exp.Name)' failed with exit code $LASTEXITCODE"
        Write-Host "Skipping remaining experiments..."
        break
    }
    
    $endTime = Get-Date
    $duration = $endTime - $startTime
    
    Write-Host ""
    Write-Host "============================================================"
    Write-Host "Experiment '$($exp.Name)' completed successfully!"
    Write-Host "Duration: $($duration.Hours)h $($duration.Minutes)m $($duration.Seconds)s"
    Write-Host "============================================================"
    Write-Host ""
    Write-Host "Waiting 10 seconds before next experiment..."
    Start-Sleep -Seconds 10
    Write-Host ""
}

Write-Host "============================================================"
Write-Host "All experiments completed!"
Write-Host "============================================================"
Write-Host ""
Write-Host "Results are saved in: results\pettingzoo_mpe\gender_transport_v1-continuous\"
Write-Host ""
Write-Host "To plot results, run:"
Write-Host "  python scripts\plot_results.py --results_dir results --output_dir figures"
Write-Host ""

