"""
GPU环境测试脚本
验证PyTorch和PyTorch Geometric是否正确安装
"""

import sys
from pathlib import Path


def test_pytorch():
    """测试PyTorch安装"""
    print("=" * 60)
    print("测试 PyTorch 安装")
    print("=" * 60)

    try:
        import torch
        print(f"✓ PyTorch版本: {torch.__version__}")

        # 检查CUDA
        cuda_available = torch.cuda.is_available()
        print(f"✓ CUDA可用: {cuda_available}")

        if cuda_available:
            print(f"  - CUDA版本: {torch.version.cuda}")
            print(f"  - cuDNN版本: {torch.backends.cudnn.version()}")
            print(f"  - GPU数量: {torch.cuda.device_count()}")

            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"  - GPU {i}: {props.name}")
                print(f"    显存: {props.total_memory / 1e9:.2f} GB")
                print(f"    计算能力: {props.major}.{props.minor}")

            # 测试GPU计算
            print("\n测试GPU计算...")
            x = torch.randn(1000, 1000).cuda()
            y = torch.randn(1000, 1000).cuda()
            z = torch.mm(x, y)
            print(f"✓ GPU计算测试通过: {z.shape}")

            # 显存信息
            print(f"\n显存使用:")
            print(f"  - 已分配: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
            print(f"  - 已保留: {torch.cuda.memory_reserved() / 1e9:.2f} GB")

        else:
            print("⚠ CUDA不可用,将使用CPU")

        print("\n✓ PyTorch安装正常")
        return True

    except ImportError as e:
        print(f"✗ PyTorch未安装: {e}")
        return False
    except Exception as e:
        print(f"✗ PyTorch测试失败: {e}")
        return False


def test_torch_geometric():
    """测试PyTorch Geometric安装"""
    print("\n" + "=" * 60)
    print("测试 PyTorch Geometric 安装")
    print("=" * 60)

    try:
        import torch
        import torch_geometric
        print(f"✓ PyTorch Geometric版本: {torch_geometric.__version__}")

        # 测试核心组件
        from torch_geometric.nn import SAGEConv, GATConv
        from torch_geometric.data import Data
        print("✓ 核心组件导入成功")

        # 测试扩展库
        try:
            import torch_scatter
            print(f"✓ torch-scatter版本: {torch_scatter.__version__}")
        except ImportError:
            print("⚠ torch-scatter未安装")

        try:
            import torch_sparse
            print(f"✓ torch-sparse版本: {torch_sparse.__version__}")
        except ImportError:
            print("⚠ torch-sparse未安装")

        try:
            import torch_cluster
            print(f"✓ torch-cluster版本: {torch_cluster.__version__}")
        except ImportError:
            print("⚠ torch-cluster未安装")

        # 创建测试数据
        print("\n测试GraphSAGE模型...")
        num_nodes = 1000
        num_features = 40
        num_edges = 5000

        x = torch.randn(num_nodes, num_features)
        edge_index = torch.randint(0, num_nodes, (2, num_edges))

        # 创建GraphSAGE层
        conv = SAGEConv(num_features, 128)
        out = conv(x, edge_index)
        print(f"✓ GraphSAGE测试通过: 输入{x.shape} -> 输出{out.shape}")

        # 如果有GPU,测试GPU上的计算
        if torch.cuda.is_available():
            print("\n测试GPU上的GNN计算...")
            x_gpu = x.cuda()
            edge_index_gpu = edge_index.cuda()
            conv_gpu = conv.cuda()

            out_gpu = conv_gpu(x_gpu, edge_index_gpu)
            print(f"✓ GPU GNN计算测试通过: {out_gpu.shape}")

        print("\n✓ PyTorch Geometric安装正常")
        return True

    except ImportError as e:
        print(f"✗ PyTorch Geometric未安装: {e}")
        print("\n安装命令:")
        print("  pip install torch-geometric")
        print("  pip install pyg-lib torch-scatter torch-sparse torch-cluster -f https://data.pyg.org/whl/torch-2.0.0+cu118.html")
        return False
    except Exception as e:
        print(f"✗ PyTorch Geometric测试失败: {e}")
        return False


def test_dependencies():
    """测试其他依赖"""
    print("\n" + "=" * 60)
    print("测试其他依赖")
    print("=" * 60)

    dependencies = [
        'numpy',
        'pandas',
        'sklearn',
        'networkx',
        'matplotlib',
        'seaborn',
        'tqdm'
    ]

    all_ok = True
    for dep in dependencies:
        try:
            module = __import__(dep)
            version = getattr(module, '__version__', 'unknown')
            print(f"✓ {dep:15s}: {version}")
        except ImportError:
            print(f"✗ {dep:15s}: 未安装")
            all_ok = False

    if all_ok:
        print("\n✓ 所有依赖安装正常")
    else:
        print("\n⚠ 部分依赖缺失")

    return all_ok


def test_project_imports():
    """测试项目模块导入"""
    print("\n" + "=" * 60)
    print("测试项目模块导入")
    print("=" * 60)

    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))

    try:
        from src.models.graph_neural_net import GraphSAGE, GraphSAGETrainer
        print("✓ 图神经网络模块导入成功")

        from src.models.traditional_ml import TraditionalMLModels
        print("✓ 传统ML模块导入成功")

        from src.features.user_features import UserFeatureExtractor
        print("✓ 特征提取模块导入成功")

        print("\n✓ 项目模块导入正常")
        return True

    except ImportError as e:
        print(f"✗ 项目模块导入失败: {e}")
        return False


def print_summary(results):
    """打印测试总结"""
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)

    all_passed = all(results.values())

    for test_name, passed in results.items():
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{test_name:30s}: {status}")

    print()
    if all_passed:
        print("🎉 所有测试通过!环境配置完成!")
        print("\n下一步:")
        print("  python scripts/06_train_gnn.py --help")
    else:
        print("⚠ 部分测试失败,请检查环境配置")
        print("\n参考文档: GPU_SETUP.md")

    print("=" * 60)


def main():
    """主测试函数"""
    print()
    print("=" * 60)
    print("GPU环境测试")
    print("=" * 60)
    print()

    results = {}

    # 运行测试
    results['PyTorch'] = test_pytorch()
    results['PyTorch Geometric'] = test_torch_geometric()
    results['依赖包'] = test_dependencies()
    results['项目模块'] = test_project_imports()

    # 打印总结
    print_summary(results)


if __name__ == "__main__":
    main()
