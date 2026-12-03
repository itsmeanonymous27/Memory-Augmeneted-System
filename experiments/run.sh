#!/bin/bash

# Export environment variables with paths
export OUTPUT_DIR="/home/shreya/Harshit/TripCraft/memory/results"    # Path to your output directory
export MODEL_NAME="qwen" #gpt-4o    #qwen    #phi4             # Model name (you can change it as needed)
export INPUT="/home/shreya/Harshit/TripCraft/memory/dataset/4user_test.csv"  # Path to your CSV file

# Navigate to the planner directory
cd /home/shreya/Harshit/TripCraft/memory/source || exit 1

# Run the Python script with the environment variables
python integrated.py \
    --model_name $MODEL_NAME \
    --output_dir $OUTPUT_DIR \
    --input $INPUT \
