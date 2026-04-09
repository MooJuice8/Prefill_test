#!/usr/bin/env python3
"""
Test script to verify the setup is correct
"""
import sys
import os
from pathlib import Path

def test_imports():
    """Test that all required imports work."""
    print("Testing imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import transformers
        print(f"✓ Transformers {transformers.__version__}")
    except ImportError as e:
        print(f"✗ Transformers import failed: {e}")
        return False
    
    try:
        import pandas
        print(f"✓ Pandas {pandas.__version__}")
    except ImportError as e:
        print(f"✗ Pandas import failed: {e}")
        return False
    
    # Test llm_cp imports
    sys.path.insert(0, str(Path(__file__).parent.parent / "llm_cp_yh"))
    
    try:
        from llm_cp.utils import comm_metrics
        print("✓ llm_cp.utils.comm_metrics")
    except ImportError as e:
        print(f"✗ comm_metrics import failed: {e}")
        return False
    
    try:
        from llm_cp.utils import quant
        print("✓ llm_cp.utils.quant")
    except ImportError as e:
        print(f"✗ quant import failed: {e}")
        return False
    
    try:
        from llm_cp.utils import eviction
        print("✓ llm_cp.utils.eviction")
    except ImportError as e:
        print(f"✗ eviction import failed: {e}")
        return False
    
    try:
        from llm_cp.utils import recomputation
        print("✓ llm_cp.utils.recomputation")
    except ImportError as e:
        print(f"✗ recomputation import failed: {e}")
        return False
    
    try:
        from llm_cp.utils import hybrid
        print("✓ llm_cp.utils.hybrid")
    except ImportError as e:
        print(f"✗ hybrid import failed: {e}")
        return False
    
    return True

def test_cuda():
    """Test CUDA availability."""
    print("\nTesting CUDA...")
    
    import torch
    
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.device_count()} devices")
        for i in range(torch.cuda.device_count()):
            print(f"  Device {i}: {torch.cuda.get_device_name(i)}")
        return True
    else:
        print("✗ CUDA not available")
        return False

def test_file_structure():
    """Test that all required files exist."""
    print("\nTesting file structure...")
    
    required_files = [
        "prefill_baseline.py",
        "prefill_quant.py",
        "prefill_eviction.py",
        "prefill_recomputation.py",
        "prefill_hybrid.py",
        "run_all_prefill_tests.sh",
        "run_comprehensive_tests.sh",
        "analyze_prefill_results.py",
        "analyze_comprehensive_results.py",
        "extract_overlap_metrics.py",
        "nsys_to_sqlite.sh",
        "README.md",
        "README_COMPREHENSIVE.md",
    ]
    
    all_exist = True
    for filename in required_files:
        filepath = Path(__file__).parent / filename
        if filepath.exists():
            print(f"✓ {filename}")
        else:
            print(f"✗ {filename} not found")
            all_exist = False
    
    return all_exist

def main():
    print("="*80)
    print("PREFILL CHECK SETUP TEST")
    print("="*80)
    print()
    
    results = []
    
    # Test imports
    results.append(("Imports", test_imports()))
    
    # Test CUDA
    results.append(("CUDA", test_cuda()))
    
    # Test file structure
    results.append(("Files", test_file_structure()))
    
    # Summary
    print()
    print("="*80)
    print("TEST SUMMARY")
    print("="*80)
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name:20s} {status}")
    
    all_passed = all(passed for _, passed in results)
    
    print()
    if all_passed:
        print("✓ All tests passed! Setup is ready.")
        print()
        print("Next steps:")
        print("  Basic tests (single CP/seq):")
        print("    bash run_all_prefill_tests.sh 32768 4")
        print()
        print("  Comprehensive tests (varying CP/seq for hypothesis validation):")
        print("    bash run_comprehensive_tests.sh \"all\" \"1 2 4 8\" \"8192 16384 32768\"")
        print("    python analyze_comprehensive_results.py")
        print()
        print("  See README_COMPREHENSIVE.md for details")
        return 0
    else:
        print("✗ Some tests failed. Please fix the issues above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())

