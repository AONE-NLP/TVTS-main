model_name=TVTS

# PEMS03_96_12_K15_M64_B0.3_TVTS_PEMSM64_al0.0001_be0.3_nb2_nhl3_dm512_el2_kn15_sl96_pl12_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.061925094574689865, mae:0.16392116248607635

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/PEMS/ \
  --data_path PEMS03.npz \
  --model_id PEMS03_96_12 \
  --model $model_name \
  --data PEMS \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 12 \
  --factor 3 \
  --enc_in 358 \
  --dec_in 358 \
  --c_out 358 \
  --des 'exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --num_blocks 2 \
  --num_hidden_layers 3 \
  --e_layers 2 \
  --M 64 \
  --beta 0.7 \
  --k_neighbors 15 \
  --dropout 0.15 \
  --gpu 1

# PEMS03_96_24_K10_M64_B0.3_TVTS_PEMSM64_al0.0001_be0.3_nb2_nhl3_dm512_el2_kn10_sl96_pl24_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.08231725543737411, mae:0.18965226411819458


python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/PEMS/ \
  --data_path PEMS03.npz \
  --model_id PEMS03_96_24 \
  --model $model_name \
  --data PEMS \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 24 \
  --factor 3 \
  --enc_in 358 \
  --dec_in 358 \
  --c_out 358 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --num_blocks 2 \
  --num_hidden_layers 3 \
  --e_layers 2 \
  --M 64 \
  --beta 0.3 \
  --k_neighbors 10 \
  --dropout 0.15 \
  --gpu 1

# PEMS03_96_48_TVTS_PEMSM64_al0.0001_be0.7_nb4_nhl3_dm512_el2_kn15_sl96_pl48_embed8_hidden512_bs16_lr0.0005_drop0.15_0  
# mse:0.12945115904808044, mae:0.23944935202598572

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/PEMS/ \
  --data_path PEMS03.npz \
  --model_id PEMS03_96_48 \
  --model $model_name \
  --data PEMS \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 48 \
  --factor 3 \
  --enc_in 358 \
  --dec_in 358 \
  --c_out 358 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.0005 \
  --num_blocks 4 \
  --num_hidden_layers 3 \
  --M 64 \
  --beta 0.7 \
  --e_layers 2 \
  --k_neighbors 15 \
  --dropout 0.15 \
  --gpu 1



python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/PEMS/ \
  --data_path PEMS03.npz \
  --model_id PEMS03_96_96 \
  --model $model_name \
  --data PEMS \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --factor 3 \
  --enc_in 358 \
  --dec_in 358 \
  --c_out 358 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.0005 \
  --num_blocks 4 \
  --num_hidden_layers 3 \
  --M 64 \
  --beta 0.7 \
  --e_layers 2 \
  --k_neighbors 30 \
  --dropout 0.15 \
  --gpu 1
