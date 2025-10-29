"""Setup script for MRT MLIR Python package."""

import os
import shutil
import subprocess
from pathlib import Path

from setuptools import setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py


class CMakeBuild(build_ext):
    """Custom build command to compile C++ extensions."""

    def run(self):
        """Build C++ extensions using CMake."""
        Path(self.build_temp).mkdir(parents=True, exist_ok=True)

        third_party_dir = str(Path(__file__).parent.parent / "build" / "third_party")
        llvm_dir = os.environ.get(
            "LLVM_DIR", third_party_dir + "/install/llvm/lib/cmake/llvm"
        )
        mlir_dir = os.environ.get(
            "MLIR_DIR", third_party_dir + "/install/llvm/lib/cmake/mlir"
        )
        llvm_external_lit = os.environ.get(
            "LLVM_EXTERNAL_LIT", third_party_dir + "/build/llvm/bin/llvm-lit"
        )

        cmake_args = [
            f"-DMLIR_DIR={mlir_dir}",
            f"-DLLVM_DIR={llvm_dir}",
            f"-DLLVM_EXTERNAL_LIT={llvm_external_lit}",
        ]
        subprocess.check_call(
            [
                "cmake",
                "-S",
                str(Path(__file__).parent),
                "-B",
                self.build_temp,
            ]
            + cmake_args
        )
        build_jobs = os.environ.get("BUILD_JOBS", "8")
        subprocess.check_call(["cmake", "--build", self.build_temp, "-j", build_jobs])

        # Copy the generated package
        python_package_dir = Path(self.build_temp) / "python_packages" / "mopt"
        target_dir = Path(self.build_lib) / "mopt"
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(python_package_dir, target_dir)

        # Optionally vendor torch_mlir Python package into the wheel for import convenience
        # Priority: TORCHMLIR_INSTALL_PREFIX env -> common relative installs
        torch_mlir_src_candidates = []
        torch_mlir_install_prefix = os.environ.get("TORCHMLIR_INSTALL_PREFIX")
        if torch_mlir_install_prefix:
            torch_mlir_src_candidates.append(
                Path(torch_mlir_install_prefix) / "python_packages" / "torch_mlir" / "torch_mlir"
            )

        # Fallback locations relative to repo
        third_party_dir = Path(__file__).parent.parent / "build" / "third_party"
        torch_mlir_src_candidates.append(
            third_party_dir / "build" / "torch_mlir" / "install" / "python_packages" / "torch_mlir" / "torch_mlir"
        )
        torch_mlir_src_candidates.append(
            third_party_dir / "install" / "torch_mlir" / "python_packages" / "torch_mlir" / "torch_mlir"
        )

        for src in torch_mlir_src_candidates:
            if src.is_dir():
                torch_mlir_dst = Path(self.build_lib) / "mopt" / "_vendor" / "torch_mlir"
                if torch_mlir_dst.exists():
                    shutil.rmtree(torch_mlir_dst)
                torch_mlir_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, torch_mlir_dst)
                break

        # Vendor LLVM libraries (so files) and MLIR Python package
        llvm_install_candidates = []
        llvm_install_prefix = os.environ.get("LLVM_INSTALL_PREFIX")
        if llvm_install_prefix:
            llvm_install_candidates.append(Path(llvm_install_prefix))
        # Fallback: derive from LLVM_DIR if set
        llvm_dir_env = os.environ.get("LLVM_DIR")
        if llvm_dir_env:
            llvm_cmake_path = Path(llvm_dir_env)
            # LLVM_DIR typically points to lib/cmake/llvm, so install is parent/parent/parent
            if llvm_cmake_path.name == "llvm" and llvm_cmake_path.parent.name == "cmake":
                llvm_install_candidates.append(llvm_cmake_path.parent.parent.parent)
        # Common relative locations
        llvm_install_candidates.append(third_party_dir / "install" / "llvm")
        llvm_install_candidates.append(
            Path(__file__).parent.parent / "build" / "third_party" / "build" / "llvm" / "install"
        )

        for llvm_install_prefix in llvm_install_candidates:
            llvm_lib_src = llvm_install_prefix / "lib"
            if llvm_lib_src.is_dir() and any(llvm_lib_src.glob("*.so*")):
                # Copy LLVM/MLIR libraries
                llvm_lib_dst = Path(self.build_lib) / "mopt" / "_vendor" / "llvm" / "lib"
                if llvm_lib_dst.exists():
                    shutil.rmtree(llvm_lib_dst)
                # Ensure target directory exists
                llvm_lib_dst.mkdir(parents=True, exist_ok=True)
                # Copy all so files and symlinks
                for item in llvm_lib_src.iterdir():
                    item_name = item.name
                    # Skip if not a .so file
                    if not (item_name.endswith(".so") or ".so." in item_name):
                        continue
                    dst_path = llvm_lib_dst / item_name
                    try:
                        if item.is_symlink():
                            # For symlinks, try to resolve and copy the actual file
                            try:
                                target = item.resolve(strict=True)
                                if target.exists():
                                    shutil.copy2(target, dst_path, follow_symlinks=False)
                                else:
                                    # Target doesn't exist, skip this symlink
                                    continue
                            except (OSError, RuntimeError):
                                # If resolve fails, try copying the symlink itself
                                try:
                                    shutil.copy2(item, dst_path, follow_symlinks=False)
                                except Exception:
                                    # Skip if copy fails
                                    continue
                        else:
                            # Regular file, copy directly
                            shutil.copy2(item, dst_path, follow_symlinks=False)
                    except Exception as e:
                        # Skip files that can't be copied (e.g., broken symlinks, missing files)
                        print(f"Warning: Failed to copy LLVM lib {item_name}: {e}")
                        continue

                # Copy MLIR Python package (mlir_core/mlir directory)
                mlir_python_src = llvm_install_prefix / "python_packages" / "mlir_core" / "mlir"
                if mlir_python_src.is_dir():
                    mlir_python_dst = Path(self.build_lib) / "mopt" / "_vendor" / "mlir"
                    if mlir_python_dst.exists():
                        shutil.rmtree(mlir_python_dst)
                    mlir_python_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(mlir_python_src, mlir_python_dst)
                break

        # Ensure mopt/__init__.py exists and inject vendor sys.path logic
        init_py = Path(self.build_lib) / "mopt" / "__init__.py"
        vendoring_snippet = (
            "\n\n# Auto-injected: enable vendored torch_mlir, mlir and LLVM lib loading\n"
            "def _mopt_enable_vendored_packages():\n"
            "    '''设置 vendored 包的 Python 路径和库路径。\n"
            "    \n"
            "    注意：这个函数不会自动调用，需要显式调用。\n"
            "    使用方式：在需要使用 vendored torch_mlir 之前调用。\n"
            "    '''\n"
            "    import os, sys\n"
            "    # Add torch_mlir to sys.path\n"
            "    _torch_mlir_vendor_dir = os.path.join(os.path.dirname(__file__), '_vendor')\n"
            "    if os.path.isdir(os.path.join(_torch_mlir_vendor_dir, 'torch_mlir')):\n"
            "        if _torch_mlir_vendor_dir not in sys.path:\n"
            "            sys.path.insert(0, _torch_mlir_vendor_dir)\n"
            "    # Add mlir to sys.path\n"
            "    _mlir_vendor_dir = os.path.join(os.path.dirname(__file__), '_vendor')\n"
            "    if os.path.isdir(os.path.join(_mlir_vendor_dir, 'mlir')):\n"
            "        if _mlir_vendor_dir not in sys.path:\n"
            "            sys.path.insert(0, _mlir_vendor_dir)\n"
            "    # Add LLVM lib directory to LD_LIBRARY_PATH for dynamic linker\n"
            "    # This is critical for subprocess and runtime dependency resolution\n"
            "    _llvm_lib_dir = os.path.join(os.path.dirname(__file__), '_vendor', 'llvm', 'lib')\n"
            "    if os.path.isdir(_llvm_lib_dir):\n"
            "        # Always update LD_LIBRARY_PATH to ensure child processes can find LLVM libs\n"
            "        ld_lib_path = os.environ.get('LD_LIBRARY_PATH', '')\n"
            "        if _llvm_lib_dir not in ld_lib_path:\n"
            "            new_ld_lib_path = f'{_llvm_lib_dir}:{ld_lib_path}' if ld_lib_path else _llvm_lib_dir\n"
            "            os.environ['LD_LIBRARY_PATH'] = new_ld_lib_path\n"
            "\n"
            "def get_llvm_lib_dir():\n"
            "    '''返回 vendored LLVM 库目录路径，供懒加载使用。'''\n"
            "    import os\n"
            "    _llvm_lib_dir = os.path.join(os.path.dirname(__file__), '_vendor', 'llvm', 'lib')\n"
            "    return _llvm_lib_dir if os.path.isdir(_llvm_lib_dir) else None\n"
        )
        if init_py.exists():
            content = init_py.read_text(encoding="utf-8")
            init_py.write_text(content + vendoring_snippet, encoding="utf-8")
        else:
            init_py.parent.mkdir(parents=True, exist_ok=True)
            init_py.write_text(vendoring_snippet, encoding="utf-8")


class BuildPyWithExt(build_py):
    def run(self):
        super().run()
        self.run_command("build_ext")


setup(
    cmdclass={
        "build_ext": CMakeBuild,
        "build_py": BuildPyWithExt,
    }
)
