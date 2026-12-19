model_name=TVTS
# traffic_96_96_TVTS_customM128_al0.0001_be0.7_nb3_nhl3_dm512_el2_kn25_sl96_pl96_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.3950255811214447, mae:0.261915663957595825

 python3 -u run.py \
   --task_name long_term_forecast \
   --is_training 1 \
   --root_path ./dataset/traffic/ \
   --data_path traffic.csv \
   --model_id traffic_96_96 \
   --model $model_name \
   --data custom \
   --features M \
   --seq_len 96 \
   --label_len 48 \
   --pred_len 96 \
   --factor 3 \
   --enc_in 862 \
   --dec_in 862 \
   --c_out 862 \
   --des 'exp' \
   --itr 1 \
   --batch_size 16 \
   --d_model 512 \
   --d_ff 1024 \
   --learning_rate 0.001 \
   --beta 0.7 \
   --num_blocks 3 \
   --e_layers 2 \
   --num_hidden_layers 3 \
   --M 128 \
   --dropout 0.15 \
   --k_neighbors 25 \
   --gpu 6

# traffic_96_192_TVTS_customM128_al0.0001_be0.7_nb3_nhl3_dm512_el2_kn10_sl96_pl192_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.4173197319507599, mae:0.271223340511

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_192 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --beta 0.7 \
  --num_blocks 3 \
  --num_hidden_layers 3 \
  --e_layers 2 \
  --M 128 \
  --dropout 0.15 \
  --k_neighbors 10 \
  --gpu 6

# traffic_96_336_TVTS_customM128_al0.0001_be0.7_nb4_nhl4_dm512_el3_kn25_sl96_pl336_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.4355546703338623, mae:0.2785732021331787

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_336 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --beta 0.7 \
  --num_blocks 4 \
  --num_hidden_layers 4 \
  --e_layers 3 \
  --M 128 \
  --dropout 0.15 \
  --k_neighbors 25 \
  --gpu 6


# traffic_96_720_TVTS_customM128_al0.0001_be0.7_nb3_nhl3_dm512_el2_kn10_sl96_pl720_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.4662338535785675, mae:0.297691229817770386

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/traffic/ \
  --data_path traffic.csv \
  --model_id traffic_96_720 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --factor 3 \
  --enc_in 862 \
  --dec_in 862 \
  --c_out 862 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --beta 0.7 \
  --num_blocks 3 \
  --num_hidden_layers 3 \
  --e_layers 2 \
  --M 128 \
  --dropout 0.15 \
  --k_neighbors 10 \
  --gpu 6