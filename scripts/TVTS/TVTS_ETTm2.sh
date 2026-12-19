model_name=TVTS

# ETTm2_96_96_TVTS_ETTm2M32_al0.0001_be0.3_nb2_nhl4_dm512_el1_kn2_sl96_pl96_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.1708010733127594, mae:0.2507048547267914

# ETTm2_96_96_TVTS_ETTm2M64_al0.0001_be0.3_nb3_nhl3_dm512_el1_kn2_sl96_pl96_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.17020757496356964, mae:0.2507442831993103

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_96 \
  --model $model_name \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'exp' \
  --itr 1 \
  --d_ff 1024 \
  --d_model 512 \
  --M 64 \
  --beta 0.3 \
  --num_blocks 3 \
  --num_hidden_layers 3 \
  --e_layers 1 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15

# ETTm2_96_192_TVTS_ETTm2M64_al0.0001_be0.3_nb2_nhl2_dm512_el2_kn2_sl96_pl192_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.23341518640518188, mae:0.292733371257782

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_192 \
  --model $model_name \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --itr 1 \
  --d_ff 1024 \
  --d_model 512 \
  --M 64 \
  --beta 0.3 \
  --num_blocks 2 \
  --num_hidden_layers 2 \
  --e_layers 2 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15

# ETTm2_96_336_TVTS_ETTm2M64_al0.0001_be0.3_nb2_nhl4_dm512_el2_kn2_sl96_pl336_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.28991857171058655, mae:0.3304675221443176

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_336 \
  --model $model_name \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --itr 1 \
  --d_ff 1024 \
  --d_model 512 \
  --M 64 \
  --beta 0.3 \
  --num_blocks 2 \
  --num_hidden_layers 4 \
  --e_layers 2 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15


# ETTm2_96_720_TVTS_ETTm2M32_al0.0001_be0.3_nb2_nhl3_dm512_el3_kn2_sl96_pl720_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.38769543170928955, mae:0.3877515962123871

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm2.csv \
  --model_id ETTm2_96_720 \
  --model $model_name \
  --data ETTm2 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --factor 3 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --des 'Exp' \
  --itr 1 \
  --d_ff 1024 \
  --d_model 512 \
  --M 32 \
  --beta 0.3 \
  --num_blocks 2 \
  --num_hidden_layers 3 \
  --e_layers 3 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15