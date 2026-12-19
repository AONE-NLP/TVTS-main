model_name=TVTS

python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/exchange_rate/ \
  --data_path exchange_rate.csv \
  --model_id exchange_rate_96_96 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 96 \
  --factor 3 \
  --enc_in 8 \
  --dec_in 8 \
  --c_out 8 \
  --des 'exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --hidden_size 512 \
  --num_blocks 2 \
  --e_layers 2 \
  --num_hidden_layers 2 \
  --M 64 \
  --beta 0.1 \
  --k_neighbors 2


python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/exchange_rate/ \
  --data_path exchange_rate.csv \
  --model_id exchange_rate_96_192 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --factor 3 \
  --enc_in 8 \
  --dec_in 8 \
  --c_out 8 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --hidden_size 512 \
  --num_blocks 2 \
  --e_layers 2 \
  --num_hidden_layers 2 \
  --M 64 \
  --gpu 2 \
  --beta 0.1 \
  --k_neighbors 2 \
  --train_epochs 3



python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/exchange_rate/ \
  --data_path exchange_rate.csv \
  --model_id exchange_rate_96_336 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 336 \
  --factor 3 \
  --enc_in 8 \
  --dec_in 8 \
  --c_out 8 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --hidden_size 512 \
  --num_blocks 2 \
  --e_layers 1 \
  --num_hidden_layers 4 \
  --M 32 \
  --beta 0.1 \
  --gpu 3 \
  --k_neighbors 2



python3 -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/exchange_rate/ \
  --data_path exchange_rate.csv \
  --model_id exchange_rate_96_720 \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 720 \
  --factor 3 \
  --enc_in 8 \
  --dec_in 8 \
  --c_out 8 \
  --des 'Exp' \
  --itr 1 \
  --batch_size 16 \
  --d_model 512 \
  --d_ff 1024 \
  --learning_rate 0.001 \
  --hidden_size 512 \
  --num_blocks 2 \
  --e_layers 2 \
  --num_hidden_layers 2 \
  --M 32 \
  --beta 0.1 \
  --gpu 3 \
  --k_neighbors 2
