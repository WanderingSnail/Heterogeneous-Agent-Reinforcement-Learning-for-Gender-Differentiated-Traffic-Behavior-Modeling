"""Environment checker – verifies that all dependencies are installed."""
import sys
from pathlib import Path

# Add the Paper root to sys.path so the bundled `harl` package is importable.
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

def check_import(module_name, package_name=None):
    """Check if a module can be imported"""
    try:
        __import__(module_name)
        print(f"[OK] {package_name or module_name} installed")
        return True
    except ImportError:
        print(f"[FAIL] {package_name or module_name} not installed")
        return False

def main():
    """Main function"""
    print("=" * 60)
    print("Checking environment dependencies...")
    print("=" * 60)
    
    # Check basic dependencies
    print("\n[Basic Dependencies]")
    basic_deps = [
        ('torch', 'PyTorch'),
        ('numpy', 'NumPy'),
        ('yaml', 'PyYAML'),
        ('matplotlib', 'Matplotlib'),
        ('pettingzoo', 'PettingZoo'),
        ('supersuit', 'SuperSuit'),
    ]
    
    basic_ok = all(check_import(name, display) for name, display in basic_deps)
    
    # Check HARL
    print("\n[HARL Framework]")
    harl_ok = check_import('harl', 'HARL')
    
    if harl_ok:
        # Check HARL submodules
        print("\n[HARL Submodules]")
        harl_modules = [
            'harl.runners',
            'harl.algorithms.actors.happo',
            'harl.algorithms.actors.mappo',
            'harl.algorithms.critics.v_critic',
            'harl.envs.pettingzoo_mpe.pettingzoo_mpe_env',
            'harl.utils.configs_tools',
        ]
        for module in harl_modules:
            check_import(module)
    
    # Check configuration files
    print("\n[Configuration Files]")
    config_dir = project_root / "configs"
    configs = [
        "gender_transport_mappo.yaml",
        "gender_transport_happo_random.yaml",
        "gender_transport_happo_fixed.yaml",
        "gender_transport_happo_female_first.yaml"
    ]
    
    config_ok = True
    for config in configs:
        config_path = config_dir / config
        if config_path.exists():
            print(f"[OK] {config} exists")
        else:
            print(f"[FAIL] {config} not found")
            config_ok = False
    
    # Summary
    print("\n" + "=" * 60)
    if basic_ok and harl_ok and config_ok:
        print("[SUCCESS] All checks passed! Environment is correctly configured.")
        return 0
    else:
        print("[ERROR] Some checks failed. Please install the missing items:")
        print("\nSuggested steps:")
        print("1. From the Paper directory run: pip install -r requirements.txt")
        print("2. Confirm that Paper/harl exists and contains the vendored HARL code")
        return 1

if __name__ == "__main__":
    sys.exit(main())

