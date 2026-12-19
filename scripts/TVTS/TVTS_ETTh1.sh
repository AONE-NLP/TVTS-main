model_name=TVTS
# ETTh1_96_96_TVTS_ETTh1M64_al0.0001_be0.3_nb3_nhl4_dm512_el3_kn2_sl96_pl96_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.3671824769496918, mae:0.3891102075576782

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_96 \
  --model $model_name \
  --data ETTh1 \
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
  --M 64 \
  --beta 0.3 \
  --num_blocks 3 \
  --num_hidden_layers 4 \
  --d_model 512 \
  --e_layers 3 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15


# ETTh1_96_192_TVTS_ETTh1al0.0001_be0.3_nb2_nhl4_dm512_el2_kn2_sl96_pl192_embed8_hidden512_bs16_lr0.001_drop0.15_0  
# mse:0.42149207367897034, mae:0.41925276341438293
python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_192 \
  --model $model_name \
  --data ETTh1 \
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
  --M 64 \
  --beta 0.3 \
  --num_blocks 2 \
  --num_hidden_layers 4 \
  --d_model 512 \
  --e_layers 2 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15


python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_336 \
  --model $model_name \
  --data ETTh1 \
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
  --beta 0.3 \
  --num_blocks 3 \
  --num_hidden_layers 3 \
  --d_model 512 \
  --e_layers 3 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15


# ETTh1_96_720_TVTS_ETTh1M64_al0.0001_be0.3_nb3_nhl4_dm512_el1_kn2_sl96_pl720_embed8_hidden512_bs16_lr0.001_drop0.15_0
# mse:0.46144168248176575, mae:0.4621311659812927
python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_96_720 \
  --model $model_name \
  --data ETTh1 \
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
  --M 64 \
  --beta 0.3 \
  --num_blocks 3 \
  --num_hidden_layers 4 \
  --d_model 512 \
  --e_layers 1 \
  --k_neighbors 2 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --dropout 0.15
