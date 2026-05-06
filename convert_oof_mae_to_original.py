"""
将 OOF_MAE_results.txt 中的 Box-Cox 空间 MAE 转换为原始空间
注意：MAE 不能直接转换（Box-Cox 是非线性变换），需要重新从 checkpoints 计算
这个脚本直接调用 compute_oof_mae.py 的 main 函数来重新计算

使用方法：
    python convert_oof_mae_to_original.py
    或者直接运行：python compute_oof_mae.py
"""

if __name__ == '__main__':
    # 导入 compute_oof_mae 模块的 main 函数
    from compute_oof_mae import main
    
    # 运行 main 函数
    main()
