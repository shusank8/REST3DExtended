#!/bin/bash

while true; do

    echo ""
    echo "===== Newton Simulation Replay ====="
    echo "1. Simpson scene"
    echo "2. T-shirt"
    echo "3. T-shirt on chair"
    echo "4. Table and napkin"
    echo "5. Exit"
    echo ""

    read -p "Select experiment: " choice

    case "$choice" in
        1)
            STEM=custom_cartoon_simpson
            STAGE=stage3_newton
            ;;
        2)
            STEM=tshirtw
            STAGE=stage3_newton
            ;;
        3)
            STEM=tshirtchair
            STAGE=stage3_newton
            ;;
        4)
            STEM=tablenap
            STAGE=stage3_newton_fixed
            ;;
        5)
            exit 0
            ;;
        *)
            echo "Invalid choice"
            continue
            ;;
    esac

    PYTHONPATH="$(pwd):${PYTHONPATH}" \
    CUDA_VISIBLE_DEVICES=0 \
    python scripts/replay_in_newton.py \
        --scene_dir "output/${STEM}/stage2" \
        --output_dir "output/${STEM}/${STAGE}" \
        --settle_steps 120 \
        --port 8080 \
        --viser

done
