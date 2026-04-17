for seed in 42 123 456 789 2024; do
  python3 train_real_data.py \
    --epochs 20 --num-train 200 --num-test 5 \
    --holdout-per-category 2 \
    --model-type filterbank_attention \
    --filterbank-K 16 \
    --hybrid-residual --hybrid-adaptive-scale \
    --hybrid-scale-mu 0.05 --hybrid-scale-init 0.2 \
    --hybrid-energy-cap 1.0 --hybrid-scale-max 1.0 \
    --run-fxlms --chunk-stride 512 --low-freq-weight 2.0 --grad-accum 2 \
    --extra-data-root "/Users/manojsingh/Desktop/PhD_Desktop/data_large" \
    --extra-scenarios 240 \
    --seed $seed \
    --save-dir outputs/seed_sweep_k16_init0p2_seed${seed}
done