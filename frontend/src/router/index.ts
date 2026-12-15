import { createRouter, createWebHistory } from 'vue-router'
import Dashboard from '@/views/Dashboard.vue'
import Detection from '@/views/Detection.vue'
import History from '@/views/History.vue'
import Library from '@/views/Library.vue'
import Annotate from '@/views/Annotate.vue'
import Training from '@/views/Training.vue'

const routes = [
  { path: '/', name: 'Dashboard', component: Dashboard, meta: { title: '仪表盘' } },
  { path: '/detection', name: 'Detection', component: Detection, meta: { title: '商品检测' } },
  { path: '/history', name: 'History', component: History, meta: { title: '检测记录' } },
  { path: '/library', name: 'Library', component: Library, meta: { title: 'SKU 库' } },
  { path: '/annotate', name: 'Annotate', component: Annotate, meta: { title: '标注工具' } },
  { path: '/training', name: 'Training', component: Training, meta: { title: '模型训练' } },
]

const router = createRouter({
  history: createWebHistory(),
  routes,
})

export default router