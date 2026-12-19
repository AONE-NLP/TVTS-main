model_name=TVTS

# ETTm1_96_96_TVTS_ETTm1al0.0001_be0.1_nb2_nhl3_dm512_el1_kn2_sl96_pl96_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.31346731090545654, mae:0.350558655500412

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_96 \
  --model $model_name \
  --data ETTm1 \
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
  --beta 0.1 \
  --num_blocks 2 \
  --num_hidden_layers 3 \
  --e_layers 1 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_192 \
  --model $model_name \
  --data ETTm1 \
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
  --beta 0.1 \
  --num_blocks 2 \
  --num_hidden_layers 2 \
  --e_layers 3 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15


# ETTm1_96_336_TVTS_ETTm1M32_al0.0001_be0.1_nb2_nhl3_dm512_el3_kn2_sl96_pl336_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.3849809169769287, mae:0.3971893401145935

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_336 \
  --model $model_name \
  --data ETTm1 \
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
  --beta 0.1 \
  --num_blocks 2 \
  --num_hidden_layers 3 \
  --e_layers 3 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_720 \
  --model $model_name \
  --data ETTm1 \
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
  --M 64 \
  --beta 0.1 \
  --num_blocks 2 \
  --num_hidden_layers 4 \
  --e_layers 3 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15
