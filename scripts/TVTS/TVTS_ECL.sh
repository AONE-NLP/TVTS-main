model_name=TVTS
# # be0.7_nb3_nhl4_dm512_el2_kn10
python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id ECL_96_96_show \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --beta 0.7 \
  --num_blocks 3 \
  --e_layers 2 \
  --num_hidden_layers 4 \
  --M 128 \
  --dropout 0.0 \
  --k_neighbors 10 \
  --gpu 5


# # M128_al0.0001_be0.7_nb3_nhl3_dm512_el2_kn20

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/electricity/ \
  --data_path electricity.csv \
  --model_id ECL_96_192_show \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --factor 3 \
  --enc_in 321 \
  --dec_in 321 \
  --c_out 321 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --beta 0.7 \
  --num_blocks 3 \
  --e_layers 3 \
  --num_hidden_layers 2 \
  --M 128 \
  --dropout 0.0 \
  --k_neighbors 20 \
  --gpu 5 

 # M256_al0.0001_be0.1_nb2_nhl4_dm512_el3_kn20_

python3 -u run.py \
   --task_name long_term_forecast \
   --is_training 1 \
   --root_path ./dataset/electricity/ \
   --data_path electricity.csv \
   --model_id ECL_96_336 \
   --model $model_name \
   --data custom \
   --features M \
   --seq_len 96 \
   --label_len 48 \
   --pred_len 336 \
   --factor 3 \
   --enc_in 321 \
   --dec_in 321 \
   --c_out 321 \
   --des 'Exp' \
   --itr 1 \
   --batch_size 16 \
   --d_model 512 \
   --d_ff 1024 \
   --learning_rate 0.001 \
   --beta 0.1 \
   --num_blocks 2 \
   --e_layers 3 \
   --num_hidden_layers 4 \
   --M 256 \
   --dropout 0.0 \
   --k_neighbors 20 \
   --gpu 5


 # ECL_96_720_TVTS_customM128_al0.0001_be0.7_nb4_nhl4_dm512_el2_kn10_sl96_pl720_embed8_hidden512_bs16_lr0.001_drop0.1_0
 # mse:0.18763025104999542, mae:0.27943000197410583
python3 -u run.py \
   --task_name long_term_forecast \
   --is_training 1 \
   --root_path ./dataset/electricity/ \
   --data_path electricity.csv \
   --model_id ECL_96_720 \
   --model $model_name \
   --data custom \
   --features M \
   --seq_len 96 \
   --label_len 48 \
   --pred_len 720 \
   --factor 3 \
   --enc_in 321 \
   --dec_in 321 \
   --c_out 321 \
   --des 'Exp' \
   --itr 1 \
   --batch_size 16 \
   --d_model 512 \
   --d_ff 1024 \
   --learning_rate 0.001 \
   --beta 0.7 \
   --num_blocks 4 \
   --e_layers 2 \
   --num_hidden_layers 4 \
   --M 128 \
   --dropout 0.1 \
   --k_neighbors 10 \
   --gpu 5

