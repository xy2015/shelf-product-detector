<template>
  <el-container class="layout">
    <el-aside width="216px">
      <div class="logo">
        <el-icon :size="22"><ShoppingCart /></el-icon>
        <span>货架商品识别</span>
      </div>
      <el-menu
        :default-active="route.path"
        router
        background-color="#304156"
        text-color="#bfcbd9"
        active-text-color="#409EFF"
      >
        <el-menu-item index="/">
          <el-icon><DataBoard /></el-icon>
          <span>仪表盘</span>
        </el-menu-item>
        <el-menu-item index="/detection">
          <el-icon><Aim /></el-icon>
          <span>商品检测</span>
        </el-menu-item>
        <el-menu-item index="/history">
          <el-icon><Clock /></el-icon>
          <span>检测记录</span>
        </el-menu-item>
        <el-menu-item index="/library">
          <el-icon><Collection /></el-icon>
          <span>SKU 库</span>
        </el-menu-item>
        <el-menu-item index="/annotate">
          <el-icon><EditPen /></el-icon>
          <span>标注工具</span>
        </el-menu-item>
        <el-menu-item index="/training">
          <el-icon><TrendCharts /></el-icon>
          <span>模型训练</span>
        </el-menu-item>
      </el-menu>
      <div class="aside-footer">v{{ version }}</div>
    </el-aside>
    <el-container>
      <el-header height="52px">
        <span class="header-title">{{ title }}</span>
        <span class="header-sub">离线模板匹配引擎 · 可选 ONNX 后端</span>
      </el-header>
      <el-main>
        <router-view />
      </el-main>
    </el-container>
  </el-container>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import api from '@/api'

const route = useRoute()
const version = ref('0.3.3')
const title = computed(() => (route.meta.title as string) || '货架商品识别系统')

onMounted(async () => {
  try {
    const { data } = await api.get<{ version: string }>('/meta')
    version.value = data.version
  } catch {
    /* the header version is cosmetic */
  }
})
</script>

<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
html, body, #app { height: 100%; }
body { font-family: 'PingFang SC', 'Microsoft YaHei', 'Helvetica Neue', Arial, sans-serif; }

.el-aside { background-color: #304156; overflow-y: auto; display: flex; flex-direction: column; }
.logo {
  height: 60px; display: flex; align-items: center; justify-content: center;
  color: #fff; font-size: 16px; font-weight: 600; gap: 8px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.1);
}
.aside-footer { margin-top: auto; padding: 12px 16px; color: #7c8ba1; font-size: 12px; }
.el-header {
  background: #fff; border-bottom: 1px solid #e6e6e6;
  display: flex; align-items: center; justify-content: space-between; padding: 0 20px;
}
.header-title { font-size: 16px; font-weight: 600; color: #303133; }
.header-sub { font-size: 12px; color: #909399; }
.el-main { background: #f0f2f5; padding: 18px; }
.card + .card { margin-top: 16px; }
.muted { color: #909399; font-size: 12px; }
</style>