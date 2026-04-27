for alpha in 0.0 0.4 0.8 1.0; 
do
    python main.py \
        --config=smpe_mpe \
        --env-config=mpe \
        with belief_scale_alpha=${alpha} \
        seed=42 \
   
done