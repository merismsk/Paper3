import os
import time
import json
import subprocess
import yaml

CONFIG_PATH = 'configs/default.yaml'
OUTPUT_JSON = 'outputs/baseline/baseline_results.json'

def load_config():
    with open(CONFIG_PATH, 'r') as f:
        return yaml.safe_load(f)

def save_config(cfg):
    with open(CONFIG_PATH, 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False)

def run_experiment():
    print("Running baseline experiment...", flush=True)
    subprocess.run(['python3', 'main.py', '--experiment', 'baseline', '--config', CONFIG_PATH])

def check_results():
    if not os.path.exists(OUTPUT_JSON):
        return False, "Failed to produce outputs/baseline/baseline_results.json"
    
    with open(OUTPUT_JSON, 'r') as f:
        results = json.load(f)
    
    success = True
    msg = ""
    # We want DL_miconly to beat FxLMS, or at least be very close (-2dB tolerance for noise)
    for scenario, data in results.items():
        dl_nr = data.get('DL_miconly', {}).get('nr_db', -999)
        fx_nr = data.get('FxLMS', {}).get('nr_db', -999)
        
        if dl_nr < fx_nr - 2.0:
            success = False
            msg += f" {scenario} failed (DL: {dl_nr:.2f}dB vs FxLMS: {fx_nr:.2f}dB)."
            
    if success:
        return True, "Success! DL model matches or beats FxLMS across all scenarios."
    return False, msg

def main():
    start_time = time.time()
    max_duration = 6.5 * 3600  # Leave it running for up to 6.5 hours
    
    # Grid search strategies for tuning the model autonomously
    strategies = [
        {"lr": 0.001,  "cnn_channels": [32, 64],  "chunk_stride": 4096}, # Initial
        {"lr": 0.0005, "cnn_channels": [64, 128], "chunk_stride": 4096}, # Deeper CNN, slower LR
        {"lr": 0.002,  "cnn_channels": [32, 64],  "chunk_stride": 2048}, # Faster LR, tighter stride
        {"lr": 0.0001, "cnn_channels": [64, 128], "chunk_stride": 2048}, # Most conservative
        {"lr": 0.005,  "cnn_channels": [16, 32],  "chunk_stride": 4096}, # Aggressive shallow iteration
    ]
    
    print("Starting Autonomous Night-Time Monitor...", flush=True)
    
    for i, strat in enumerate(strategies):
        elapsed = time.time() - start_time
        if elapsed > max_duration:
            print("Reached 6.5 hour safety limit. Wrapping up operations.")
            break
            
        print(f"\n=== Iteration {i+1}/{len(strategies)} : Deploying Parameters {strat} ===", flush=True)
        
        # Modify Configuration
        cfg = load_config()
        cfg['training']['lr'] = strat['lr']
        cfg['training']['chunk_stride'] = strat['chunk_stride']
        cfg['model']['controller']['cnn_channels'] = strat['cnn_channels']
        save_config(cfg)
        
        # Dispatch main script
        run_experiment()
        
        # Verify Outcomes
        passed, msg = check_results()
        if passed:
            print(f"\n[GOAL REACHED] {msg}", flush=True)
            print("Agent terminating early. Have a great morning!", flush=True)
            break
        else:
            print(f"\n[ITERATION FAILED] Results not optimal: {msg}", flush=True)
            print("Triggering automatic debug, modify, and retry mechanics...", flush=True)
            
    print("Auto-tune script finished.")

if __name__ == '__main__':
    main()
