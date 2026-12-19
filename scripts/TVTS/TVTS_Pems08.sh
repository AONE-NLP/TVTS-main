model_name=TVTS
# PEMS08_96_12_K15_M64_B0.3_TVTS_PEMSM64_al0.0001_be0.3_nb2_nhl3_dm512_el2_kn15_sl96_pl12_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.070294322144985199, mae:0.16930005292892456
python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/PEMS/ \
  --data_path PEMS08.npz \
  --model_id PEMS08_96_12 \
  --model $model_name \
  --data PEMS \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 12 \
  --factor 3 \
  --enc_in 170 \
  --dec_in 170 \
  --c_out 170 \
  --des 'exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --num_blocks 2 \
  --num_hidden_layers 3 \
  --M 64 \
  --beta 0.3 \
  --e_layers 2 \
  --k_neighbors 15 \
  --dropout 0.15 \
  --gpu 6

# PEMS08_96_24_K10_M64_B0.3_TVTS_PEMSM64_al0.0001_be0.3_nb2_nhl3_dm512_el2_kn10_sl96_pl24_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.09575483947992325, mae:0.19434764981269836

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/PEMS/ \
  --data_path PEMS08.npz \
  --model_id PEMS08_96_24 \
  --model $model_name \
  --data PEMS \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 24 \
  --factor 3 \
  --enc_in 170 \
  --dec_in 170 \
  --c_out 170 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --num_blocks 2 \
  --num_hidden_layers 3 \
  --M 64 \
  --beta 0.3 \
  --e_layers 2 \
  --k_neighbors 10 \
  --dropout 0.15 \
  --gpu 6

# PEMS08_96_48_TVTS_PEMSM64_al0.0001_be0.7_nb4_nhl3_dm512_el2_kn10_sl96_pl48_embed8_hidden512_bs16_lr0.0005_drop0.15_0  
# mse:0.15476150810718536, mae:0.249182042610645294

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/PEMS/ \
  --data_path PEMS08.npz \
  --model_id PEMS08_96_48 \
  --model $model_name \
  --data PEMS \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 48 \
  --factor 3 \
  --enc_in 170 \
  --dec_in 170 \
  --c_out 170 \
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
  --k_neighbors 10 \
  --dropout 0.15 \
  --gpu 6


python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/PEMS/ \
  --data_path PEMS08.npz \
  --model_id PEMS08_96_96 \
  --model $model_name \
  --data PEMS \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --factor 3 \
  --enc_in 170 \
  --dec_in 170 \
  --c_out 170 \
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
  --k_neighbors 10 \
  --dropout 0.15 \
  --gpu 6
