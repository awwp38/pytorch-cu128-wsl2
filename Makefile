# Makefile for PyTorch cu132 WSL2 LD_PRELOAD fix
#
# 在 WSL2 Ubuntu-24.04 中运行：
#   make          # 编译 v5（最终版）
#   make v3       # 编译 v3（早期版）
#   make v4       # 编译 v4（v3改进版）
#   make clean    # 清理
#   make test     # 测试 LD_PRELOAD

CC       = gcc
CFLAGS   = -shared -fPIC -O2 -g
INCS     = -I/usr/local/cuda/include
LIBS     = -ldl -lpthread
WARN     = -Wall -Wextra -Wno-unused-parameter

# 默认目标
TARGET   = libcudart_fix_v5.so

.PHONY: all v3 v4 v5 clean test

all: v5

v3: cudart_fix_v3.c
	$(CC) $(CFLAGS) $(INCS) -o $@ $< $(LIBS) $(WARN)

v4: cudart_fix_v4.c
	$(CC) $(CFLAGS) $(INCS) -o $@ $< $(LIBS) $(WARN)

v5: src/cudart_fix_v5.c
	$(CC) $(CFLAGS) $(INCS) -o $@ $< $(LIBS) $(WARN)

# 应用 fix_v5_v4.py（构造器+RTLD_NEXT替换）
apply-v4-fix:
	python3 src/fix_v5_v4.py src/cudart_fix_v5.c
	$(MAKE) v5

clean:
	rm -f libcudart_fix_v3.so libcudart_fix_v4.so libcudart_fix_v5.so

# 测试（WSL2中运行）
test:
	@echo "=== 测试 PyTorch ===" && \
	LD_PRELOAD=./$(TARGET) python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device count:', torch.cuda.device_count() if torch.cuda.is_available() else 0)" 2>&1 || \
	(echo "=== 失败，查看日志 ===" && cat /tmp/cudart_fix_v5.log 2>/dev/null || echo "日志文件不存在")

# 编译并测试
build-and-test: v5 test

# 查看日志
log:
	@cat /tmp/cudart_fix_v5.log 2>/dev/null || echo "日志文件不存在"

# 清日志
log-clean:
	rm -f /tmp/cudart_fix_v5.log
