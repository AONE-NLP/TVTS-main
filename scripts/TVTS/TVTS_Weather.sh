# weather_96_96_TVTS_customM128_al0.0001_be0.7_nb3_nhl3_dm512_el3_kn10_sl96_pl96_embed8_hidden512_bs32_lr0.0005_drop0.0_0  
# mse:0.15433308684825897, mae:0.1978077163696289
 model_name=TVTS

 python3 -u run.py \
   --task_name long_term_forecast \
   --is_training 1 \
   --root_path ./dataset/weather/ \
   --data_path weather.csv \
   --model_id weather_96_96 \
   --model $model_name \
   --data custom \
   --features M \
   --seq_len 96 \
   --label_len 48 \
   --pred_len 96 \
   --factor 3 \
   --enc_in 21 \
   --dec_in 21 \
   --c_out 21 \
   --des 'exp' \
   --itr 1 \
   --batch_size 32 \
   --d_model 512 \
   --d_ff 1024 \
   --learning_rate 0.0005 \
   --beta 0.7 \
   --num_blocks 3 \
   --num_hidden_layers 3 \
   --e_layers 3 \
   --M 128 \
   --dropout 0.0 \
   --k_neighbors 10 \
   --gpu 4

 # weather_96_192_TVTS_customM128_al0.0001_be0.7_nb3_nhl4_dm512_el2_kn2_sl96_pl192_embed8_hidden512_bs32_lr0.001_drop0.0_0
 # mse:0.2031281328780594, mae:0.2448888123035431

 python3 -u run.py \
   --task_name long_term_forecast \
   --is_training 1 \
   --root_path ./dataset/weather/ \
   --data_path weather.csv \
   --model_id weather_96_192 \
   --model $model_name \
   --data custom \
   --features M \
   --seq_len 96 \
   --label_len 48 \
   --pred_len 192 \
   --factor 3 \
   --enc_in 21 \
   --dec_in 21 \
   --c_out 21 \
   --des 'Exp' \
   --itr 1 \
   --batch_size 32 \
   --d_model 512 \
   --d_ff 1024 \
   --learning_rate 0.001 \
   --beta 0.7 \
   --num_blocks 3 \
   --num_hidden_layers 4 \
   --e_layers 2 \
   --M 128 \
   --dropout 0.0 \
   --k_neighbors 2 \
   --gpu 4

 # weather_96_336_TVTS_customM128_al0.0001_be0.7_nb4_nhl3_dm512_el2_kn2_sl96_pl336_embed8_hidden512_bs32_lr0.001_drop0.0_0
 # mse:0.2622594575881958, mae:0.2872141172885895

 python3 -u run.py \
   --task_name long_term_forecast \
   --is_training 1 \
   --root_path ./dataset/weather/ \
   --data_path weather.csv \
   --model_id weather_96_336 \
   --model $model_name \
   --data custom \
   --features M \
   --seq_len 96 \
   --label_len 48 \
   --pred_len 336 \
   --factor 3 \
   --enc_in 21 \
   --dec_in 21 \
   --c_out 21 \
   --des 'Exp' \
   --itr 1 \
   --batch_size 32 \
   --d_model 512 \
   --d_ff 1024 \
   --learning_rate 0.001 \
   --beta 0.7 \
   --num_blocks 4 \
   --e_layers 3 \
   --num_hidden_layers 2 \
   --M 128 \
   --dropout 0.0 \
   --k_neighbors 2 \
   --gpu 4

 # weather_96_720_TVTS_customM128_al0.0001_be0.3_nb4_nhl4_dm512_el3_kn2_sl96_pl720_embed8_hidden512_bs32_lr0.0005_drop0.0_0
 # mse:0.34218630599975586, mae:0.33899285101890564

 python3 -u run.py \
   --task_name long_term_forecast \
   --is_training 1 \
   --root_path ./dataset/weather/ \
   --data_path weather.csv \
   --model_id weather_96_720 \
   --model $model_name \
   --data custom \
   --features M \
   --seq_len 96 \
   --label_len 48 \
   --pred_len 720 \
   --factor 3 \
   --enc_in 21 \
   --dec_in 21 \
   --c_out 21 \
   --des 'Exp' \
   --itr 1 \
   --batch_size 32 \
   --d_model 512 \
   --d_ff 1024 \
   --learning_rate 0.0005 \
   --beta 0.3 \
   --num_blocks 4 \
   --e_layers 4 \
   --num_hidden_layers 3 \
   --M 128 \
   --dropout 0.0 \
   --k_neighbors 2 \
   --gpu 4