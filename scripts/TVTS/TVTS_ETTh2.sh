model_name=TVTS
# ETTh2_96_96_TVTS_ETTh2M32_al0.0001_be0.3_nb3_nhl2_dm512_el1_kn2_sl96_pl96_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.2812874418735504, mae:0.33223567123413086
python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_96_96 \
  --model $model_name \
  --data ETTh2 \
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
  --M 32 \
  --beta 0.3 \
  --num_blocks 3 \
  --num_hidden_layers 2 \
  --d_model 512 \
  --e_layers 1 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15
  
  
# ETTh2_96_192_TVTS_ETTh2M32_al0.0001_be0.3_nb2_nhl3_dm512_el2_kn2_sl96_pl192_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.35519319467544556, mae:0.37901251220703125

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_96_192 \
  --model $model_name \
  --data ETTh2 \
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
  --M 32 \
  --beta 0.3 \
  --num_blocks 3 \
  --num_hidden_layers 2 \
  --d_model 512 \
  --e_layers 2 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15

# ETTh2_96_336_TVTS_ETTh2M32_al0.0001_be0.1_nb3_nhl2_dm512_el1_kn2_sl96_pl336_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.405348632144928, mae:0.4163546257019043

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_96_336 \
  --model $model_name \
  --data ETTh2 \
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
  --M 32 \
  --beta 0.1 \
  --num_blocks 3 \
  --num_hidden_layers 2 \
  --d_model 512 \
  --e_layers 1 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15

# ETTh2_96_720_TVTS_ETTh2M32_al0.0001_be0.3_nb2_nhl2_dm512_el1_kn2_sl96_pl720_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.4102794033527374, mae:0.43194227089881897

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh2.csv \
  --model_id ETTh2_96_720 \
  --model $model_name \
  --data ETTh2 \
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
  --M 32 \
  --beta 0.3 \
  --num_blocks 2 \
  --num_hidden_layers 2 \
  --d_model 512 \
  --e_layers 1 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15
