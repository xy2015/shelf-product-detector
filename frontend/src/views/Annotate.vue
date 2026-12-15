<template>
  <el-row :gutter="16">
    <el-col :xs="24" :md="7">
      <el-card shadow="never">
        <template #header>
          <div class="card-header">
            <span>数据集图片</span>
            <el-button size="small" @click="uploadImage">上传</el-button>
          </div>
        </template>

        <div class="stats muted">
          图片 {{ stats.images }} · 已标注 {{ stats.labeled_images }} · 框 {{ stats.boxes }} · 类别 {{ stats.classes }}
        </div>

        <div class="import">
          <el-input v-model="recordId" placeholder="检测记录 #" size="small" style="width: 120px" />
          <el-button size="small" type="primary" plain @click="importFromRecord">从记录预标注</el-button>
        </div>

        <el-scrollbar height="380px">
          <div
            v-for="name in images"
            :key="name"
            class="image-item"
            :class="{ active: name === current }"
            @click="selectImage(name)"
          >
            <span class="image-name">{{ name }}</span>
          </div>
          <el-empty v-if="!images.length" description="还没有图片" :image-size="60" />
        </el-scrollbar>
      </el-card>
    </el-col>

    <el-col :xs="24" :md="17">
      <el-card shadow="never">
        <template #header>
          <div class="card-header">
            <span>标注：{{ current || '未选择图片' }}</span>
            <div class="tools">
              <el-select v-model="currentClass" size="small" style="width: 160px" placeholder="类别">
                <el-option
                  v-for="(name, index) in classes"
                  :key="name"
                  :label="`${index} · ${name}`"
                  :value="index"
                />
              </el-select>
              <el-button size="small" @click="clearBoxes" :disabled="!current">清空</el-button>
              <el-button size="small" type="primary" :disabled="!current" :loading="saving" @click="save">
                保存标注
              </el-button>
            </div>
          </div>
        </template>

        <el-alert
          type="info"
          :closable="false"
          show-icon
          title="在图片上按住左键拖拽即可新增框，右键点击框可删除。保存后写入 YOLO 标签文件。"
          style="margin-bottom: 10px"
        />

        <div class="canvas-wrap">
          <canvas
            ref="canvasRef"
            @mousedown="onMouseDown"
            @mousemove="onMouseMove"
            @mouseup="onMouseUp"
            @mouseleave="onMouseUp"
            @contextmenu.prevent="onRightClick"
          ></canvas>
          <el-empty v-if="!current" description="请选择左侧图片" :image-size="70" />
        </div>
      </el-card>
    </el-col>
  </el-row>
</template>

<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { annotateApi } from '@/api'
import type { LabelBox } from '@/api'

const images = ref<string[]>([])
const classes = ref<string[]>([])
const stats = ref({ images: 0, labeled_images: 0, boxes: 0, classes: 0 })
const current = ref('')
const currentClass = ref(0)
const saving = ref(false)
const recordId = ref('')
const canvasRef = ref<HTMLCanvasElement | null>(null)
const boxes = ref<LabelBox[]>([])

const COLORS = ['#409EFF', '#67C23A', '#E6A23C', '#F56C6C', '#9B59B6', '#16A085', '#D35400']

let image: HTMLImageElement | null = null
let dragging = false
let start = { x: 0, y: 0 }
let previewBox: { x: number; y: number; w: number; h: number } | null = null
let scale = 1

function draw() {
  const canvas = canvasRef.value
  if (!canvas || !image) return
  const context = canvas.getContext('2d')
  if (!context) return

  context.clearRect(0, 0, canvas.width, canvas.height)
  context.drawImage(image, 0, 0, canvas.width, canvas.height)

  context.lineWidth = 2
  context.font = '12px sans-serif'
  boxes.value.forEach((box, index) => {
    const color = COLORS[box.cls % COLORS.length]
    const x = (box.cx - box.w / 2) * canvas.width
    const y = (box.cy - box.h / 2) * canvas.height
    const w = box.w * canvas.width
    const h = box.h * canvas.height
    context.strokeStyle = color
    context.strokeRect(x, y, w, h)
    const label = `${box.cls} ${classes.value[box.cls] ?? ''}`
    const textWidth = context.measureText(label).width
    context.fillStyle = color
    context.fillRect(x, y - 16, textWidth + 8, 16)
    context.fillStyle = '#fff'
    context.fillText(label, x + 4, y - 4)
    context.fillStyle = 'rgba(0,0,0,0.45)'
    context.fillText(String(index + 1), x + 4, y + 14)
  })

  if (previewBox) {
    context.setLineDash([5, 4])
    context.strokeStyle = '#409EFF'
    context.strokeRect(previewBox.x, previewBox.y, previewBox.w, previewBox.h)
    context.setLineDash([])
  }
}

function fitCanvas() {
  const canvas = canvasRef.value
  if (!canvas || !image) return
  const maxWidth = 820
  scale = Math.min(1, maxWidth / image.width)
  canvas.width = Math.round(image.width * scale)
  canvas.height = Math.round(image.height * scale)
  draw()
}

async function selectImage(name: string) {
  current.value = name
  boxes.value = []
  image = new Image()
  image.onload = () => {
    fitCanvas()
    loadLabels(name)
  }
  image.src = annotateApi.imageUrl(name)
}

async function loadLabels(name: string) {
  try {
    const { data } = await annotateApi.labels(name)
    boxes.value = data.boxes
    draw()
  } catch {
    ElMessage.error('标签读取失败')
  }
}

function onMouseDown(event: MouseEvent) {
  const canvas = canvasRef.value
  if (!canvas || !image) return
  const rect = canvas.getBoundingClientRect()
  start = { x: event.clientX - rect.left, y: event.clientY - rect.top }
  dragging = true
}

function onMouseMove(event: MouseEvent) {
  if (!dragging) return
  const canvas = canvasRef.value
  if (!canvas) return
  const rect = canvas.getBoundingClientRect()
  const x = Math.max(0, Math.min(event.clientX - rect.left, canvas.width))
  const y = Math.max(0, Math.min(event.clientY - rect.top, canvas.height))
  previewBox = {
    x: Math.min(start.x, x),
    y: Math.min(start.y, y),
    w: Math.abs(x - start.x),
    h: Math.abs(y - start.y),
  }
  draw()
}

function onMouseUp() {
  if (!dragging) return
  dragging = false
  const canvas = canvasRef.value
  if (!canvas || !previewBox) return
  if (previewBox.w > 4 && previewBox.h > 4) {
    boxes.value.push({
      cls: currentClass.value,
      cx: (previewBox.x + previewBox.w / 2) / canvas.width,
      cy: (previewBox.y + previewBox.h / 2) / canvas.height,
      w: previewBox.w / canvas.width,
      h: previewBox.h / canvas.height,
    })
  }
  previewBox = null
  draw()
}

function onRightClick(event: MouseEvent) {
  const canvas = canvasRef.value
  if (!canvas) return
  const rect = canvas.getBoundingClientRect()
  const x = (event.clientX - rect.left) / canvas.width
  const y = (event.clientY - rect.top) / canvas.height
  const index = boxes.value.findIndex(
    (box) =>
      Math.abs(box.cx - x) <= box.w / 2 && Math.abs(box.cy - y) <= box.h / 2
  )
  if (index >= 0) {
    boxes.value.splice(index, 1)
    draw()
  }
}

function clearBoxes() {
  boxes.value = []
  draw()
}

async function save() {
  if (!current.value) return
  saving.value = true
  try {
    const { data } = await annotateApi.saveLabels(current.value, boxes.value)
    ElMessage.success(`已保存 ${data.count} 个框`)
    loadStats()
  } catch (error: any) {
    ElMessage.error(error?.response?.data?.detail || '保存失败')
  } finally {
    saving.value = false
  }
}

async function uploadImage() {
  const input = document.createElement('input')
  input.type = 'file'
  input.accept = '.jpg,.jpeg,.png,.bmp,.webp'
  input.onchange = async () => {
    const file = input.files?.[0]
    if (!file) return
    try {
      const { data } = await annotateApi.uploadDatasetImage(file)
      ElMessage.success('已加入数据集')
      await loadStats()
      await loadImages()
      selectImage(data.name)
    } catch (error: any) {
      ElMessage.error(error?.response?.data?.detail || '上传失败')
    }
  }
  input.click()
}

async function importFromRecord() {
  const id = Number(recordId.value)
  if (!id) {
    ElMessage.warning('请输入检测记录编号')
    return
  }
  try {
    const { data } = await annotateApi.fromRecord(id)
    ElMessage.success(`已生成 ${data.boxes} 个预标注框`)
    await loadStats()
    await loadImages()
    selectImage(data.name)
  } catch (error: any) {
    ElMessage.error(error?.response?.data?.detail || '导入失败')
  }
}

async function loadImages() {
  const { data } = await annotateApi.images()
  images.value = data.images
}

async function loadStats() {
  const { data } = await annotateApi.stats()
  stats.value = data
}

async function loadClasses() {
  const { data } = await annotateApi.classes()
  classes.value = data.classes
}

onMounted(async () => {
  await Promise.all([loadImages(), loadStats(), loadClasses()])
  if (images.value.length) selectImage(images.value[0])
})
</script>

<style scoped>
.card-header { display: flex; align-items: center; justify-content: space-between; }
.tools { display: flex; gap: 8px; align-items: center; }
.stats { margin-bottom: 8px; }
.import { display: flex; gap: 8px; margin-bottom: 10px; }
.image-item {
  padding: 8px 10px;
  border-radius: 4px;
  font-size: 13px;
  color: #606266;
  cursor: pointer;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.image-item:hover { background: #f5f7fa; }
.image-item.active { background: #ecf5ff; color: #409eff; font-weight: 600; }
.canvas-wrap { display: flex; justify-content: center; min-height: 420px; }
canvas { max-width: 100%; border: 1px solid #ebeef5; border-radius: 4px; cursor: crosshair; }
.muted { color: #909399; font-size: 12px; }
</style>