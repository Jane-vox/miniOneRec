export NCCL_IB_DISABLE=1        # 完全禁用 IB/RoCE
export WANDB_DISABLED=true      # 彻底关闭 wandb（必须加）
export SWANLAB_API_KEY=CJQosvPXZWJC0qMHCKfwU

# Office_Products, Industrial_and_Scientific
for category in "Industrial_and_Scientific"; do
    train_file=$(ls -f ./data/Amazon/train/${category}*11.csv)
    eval_file=$(ls -f ./data/Amazon/valid/${category}*11.csv)
    test_file=$(ls -f ./data/Amazon/test/${category}*11.csv)
    info_file=$(ls -f ./data/Amazon/info/${category}*.txt)
    echo ${train_file} ${eval_file} ${info_file} ${test_file}
    
    torchrun --nproc_per_node 2 \
            sft.py \
            --base_model ./models/Qwen2.5-1.5B-Instruct \
            --batch_size 128 \
            --micro_batch_size 4 \
            --train_file ${train_file} \
            --eval_file ${eval_file} \
            --output_dir output_dir/sft_output/${category} \
            --swanlab_project miniOneRec \
            --swanlab_run_name sft_${category} \
            --category ${category} \
            --train_from_scratch False \
            --seed 42 \
            --sid_index_path ./data/Amazon/index/Industrial_and_Scientific.index.json \
            --item_meta_path ./data/Amazon/index//Industrial_and_Scientific.item.json \
            --freeze_LLM False \
            2>&1 | tee ./logs/sft_${category}.log
done
