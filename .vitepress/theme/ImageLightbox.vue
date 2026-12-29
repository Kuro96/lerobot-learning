<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import { useLightbox } from './useLightbox'

const MIN_SCALE = 0.5
const MAX_SCALE = 5

const { activeItem, close } = useLightbox()

const scale = ref(1)
const translateX = ref(0)
const translateY = ref(0)
const dragging = ref(false)
const animating = ref(false)
const viewportW = ref(1280)
const viewportH = ref(800)

let pointerStartX = 0
let pointerStartY = 0
let startTx = 0
let startTy = 0
let movedDuringDrag = false
let suppressBackdropClick = false
let savedBodyOverflow: string | null = null

const zoomPercent = computed(() => `${Math.round(scale.value * 100)}%`)

const svgBoxStyle = computed(() => {
  const item = activeItem.value
  if (!item || item.kind !== 'svg') return undefined
  const maxW = Math.max(240, viewportW.value * 0.88 - 48)
  const maxH = Math.max(200, viewportH.value * 0.80 - 48)
  const fit = Math.min(maxW / item.width, maxH / item.height, 2)
  return {
    width: `${Math.round(item.width * fit)}px`,
    height: `${Math.round(item.height * fit)}px`,
  }
})

const stageStyle = computed(() => ({
  transform: `translate3d(${translateX.value}px, ${translateY.value}px, 0) scale(${scale.value})`,
  transition: animating.value ? 'transform 160ms ease-out' : 'none',
}))

function clampScale(next: number): number {
  return Math.min(MAX_SCALE, Math.max(MIN_SCALE, next))
}

function updateViewport() {
  viewportW.value = window.innerWidth
  viewportH.value = window.innerHeight
}

function resetView(animate = true) {
  animating.value = animate
  scale.value = 1
  translateX.value = 0
  translateY.value = 0
}

function zoomAt(targetScale: number, clientX: number, clientY: number, animate = false) {
  const oldScale = scale.value
  const newScale = clampScale(targetScale)
  if (newScale === oldScale) return

  const cx = clientX - viewportW.value / 2
  const cy = clientY - viewportH.value / 2
  const ratio = newScale / oldScale

  animating.value = animate
  translateX.value = cx - (cx - translateX.value) * ratio
  translateY.value = cy - (cy - translateY.value) * ratio
  scale.value = newScale
}

function zoomBy(factor: number) {
  zoomAt(scale.value * factor, viewportW.value / 2, viewportH.value / 2, true)
}

function onWheel(event: WheelEvent) {
  event.preventDefault()
  const sensitivity = event.ctrlKey ? 0.01 : 0.0015
  const factor = Math.exp(-event.deltaY * sensitivity)
  zoomAt(scale.value * factor, event.clientX, event.clientY, false)
}

function onDoubleClick(event: MouseEvent) {
  if (Math.abs(scale.value - 1) > 0.05) {
    resetView(true)
  } else {
    zoomAt(2, event.clientX, event.clientY, true)
  }
}

function onPointerDown(event: PointerEvent) {
  if (event.pointerType === 'mouse' && event.button !== 0) return
  const target = event.currentTarget as HTMLElement | null
  target?.setPointerCapture(event.pointerId)
  animating.value = false
  dragging.value = true
  movedDuringDrag = false
  pointerStartX = event.clientX
  pointerStartY = event.clientY
  startTx = translateX.value
  startTy = translateY.value
}

function onPointerMove(event: PointerEvent) {
  if (!dragging.value) return
  const dx = event.clientX - pointerStartX
  const dy = event.clientY - pointerStartY
  if (Math.hypot(dx, dy) > 4) {
    movedDuringDrag = true
  }
  translateX.value = startTx + dx
  translateY.value = startTy + dy
}

function onPointerUp(event: PointerEvent) {
  if (!dragging.value) return
  const target = event.currentTarget as HTMLElement | null
  if (target?.hasPointerCapture(event.pointerId)) {
    target.releasePointerCapture(event.pointerId)
  }
  dragging.value = false
  if (movedDuringDrag) {
    suppressBackdropClick = true
    window.setTimeout(() => {
      suppressBackdropClick = false
    }, 0)
  }
}

function onBackdropClick(event: MouseEvent) {
  if (suppressBackdropClick) {
    suppressBackdropClick = false
    return
  }
  if (event.target === event.currentTarget) {
    close()
  }
}

function onKeyDown(event: KeyboardEvent) {
  if (!activeItem.value) return
  if (event.key === 'Escape') {
    event.preventDefault()
    close()
  } else if (event.key === '+' || event.key === '=') {
    event.preventDefault()
    zoomBy(1.25)
  } else if (event.key === '-' || event.key === '_') {
    event.preventDefault()
    zoomBy(1 / 1.25)
  } else if (event.key === '0') {
    event.preventDefault()
    resetView(true)
  }
}

function lockBodyScroll() {
  if (savedBodyOverflow === null) {
    savedBodyOverflow = document.body.style.overflow
  }
  document.body.style.overflow = 'hidden'
}

function unlockBodyScroll() {
  if (savedBodyOverflow !== null) {
    document.body.style.overflow = savedBodyOverflow
    savedBodyOverflow = null
  }
}

watch(activeItem, (item) => {
  if (typeof window === 'undefined') return
  if (item) {
    updateViewport()
    resetView(false)
    lockBodyScroll()
    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('resize', updateViewport)
  } else {
    unlockBodyScroll()
    window.removeEventListener('keydown', onKeyDown)
    window.removeEventListener('resize', updateViewport)
  }
})

onUnmounted(() => {
  if (typeof window === 'undefined') return
  unlockBodyScroll()
  window.removeEventListener('keydown', onKeyDown)
  window.removeEventListener('resize', updateViewport)
})
</script>

<template>
  <Teleport to="body">
    <Transition name="vp-lightbox-fade">
      <div
        v-if="activeItem"
        class="vp-lightbox-backdrop"
        role="dialog"
        aria-modal="true"
        aria-label="图像放大预览"
        @click="onBackdropClick"
        @wheel.prevent="onWheel"
      >
        <div class="vp-lightbox-toolbar" @click.stop>
          <button
            type="button"
            class="vp-lightbox-btn"
            aria-label="缩小"
            title="缩小 (-)"
            :disabled="scale <= MIN_SCALE"
            @click="zoomBy(1 / 1.25)"
          >
            −
          </button>
          <button
            type="button"
            class="vp-lightbox-btn vp-lightbox-btn-reset"
            aria-label="重置缩放"
            title="重置视图 (0)"
            @click="resetView(true)"
          >
            {{ zoomPercent }}
          </button>
          <button
            type="button"
            class="vp-lightbox-btn"
            aria-label="放大"
            title="放大 (+)"
            :disabled="scale >= MAX_SCALE"
            @click="zoomBy(1.25)"
          >
            +
          </button>
          <span class="vp-lightbox-divider" aria-hidden="true" />
          <button
            type="button"
            class="vp-lightbox-btn vp-lightbox-btn-close"
            aria-label="关闭预览"
            title="关闭 (Esc)"
            @click="close"
          >
            ×
          </button>
        </div>

        <div
          class="vp-lightbox-stage"
          :class="{ 'is-dragging': dragging }"
          :style="stageStyle"
          @pointerdown="onPointerDown"
          @pointermove="onPointerMove"
          @pointerup="onPointerUp"
          @pointercancel="onPointerUp"
          @dblclick.prevent="onDoubleClick"
          @click.stop
        >
          <div
            v-if="activeItem.kind === 'svg'"
            class="vp-lightbox-card vp-lightbox-svg"
            :style="svgBoxStyle"
            v-html="activeItem.html"
          />
          <img
            v-else
            :src="activeItem.src"
            :alt="activeItem.alt || ''"
            class="vp-lightbox-img"
            draggable="false"
          />
        </div>

        <div class="vp-lightbox-footer" @click.stop>
          <span v-if="activeItem.alt" class="vp-lightbox-caption">{{ activeItem.alt }}</span>
          <span class="vp-lightbox-hint">滚轮缩放 · 拖拽平移 · 双击切换 · Esc 关闭</span>
        </div>
      </div>
    </Transition>
  </Teleport>
</template>

<style scoped>
.vp-lightbox-backdrop {
  position: fixed;
  inset: 0;
  z-index: 200;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  background: rgba(15, 18, 24, 0.78);
  backdrop-filter: blur(4px);
  touch-action: none;
  user-select: none;
}

.vp-lightbox-toolbar {
  position: fixed;
  top: 16px;
  right: 16px;
  z-index: 202;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 6px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--vp-c-bg-elv);
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
}

.vp-lightbox-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 32px;
  height: 32px;
  padding: 0 8px;
  border: none;
  border-radius: 6px;
  background: transparent;
  color: var(--vp-c-text-1);
  font-size: 16px;
  line-height: 1;
  cursor: pointer;
  transition: background-color 120ms ease, color 120ms ease;
}

.vp-lightbox-btn:hover:not(:disabled) {
  background: var(--vp-c-default-soft);
}

.vp-lightbox-btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.vp-lightbox-btn-reset {
  min-width: 56px;
  font-family: var(--vp-font-family-mono);
  font-size: 13px;
  font-weight: 500;
}

.vp-lightbox-btn-close {
  font-size: 20px;
}

.vp-lightbox-divider {
  width: 1px;
  height: 18px;
  margin: 0 2px;
  background: var(--vp-c-divider);
}

.vp-lightbox-stage {
  cursor: grab;
  transform-origin: center center;
  will-change: transform;
}

.vp-lightbox-stage.is-dragging {
  cursor: grabbing;
}

.vp-lightbox-card {
  box-sizing: content-box;
  padding: 20px 24px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  background: var(--vp-c-bg-soft);
  box-shadow: 0 18px 48px rgba(0, 0, 0, 0.36);
}

.vp-lightbox-svg :deep(svg) {
  width: 100% !important;
  height: 100% !important;
  max-width: none !important;
  display: block;
}

.vp-lightbox-img {
  max-width: 88vw;
  max-height: 82vh;
  border-radius: 8px;
  object-fit: contain;
  display: block;
  box-shadow: 0 18px 48px rgba(0, 0, 0, 0.36);
}

.vp-lightbox-footer {
  position: fixed;
  bottom: 16px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 202;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
  max-width: 90vw;
  padding: 6px 14px;
  border-radius: 999px;
  background: rgba(15, 18, 24, 0.72);
  color: rgba(255, 255, 255, 0.88);
  font-size: 12.5px;
  line-height: 1.4;
  text-align: center;
  pointer-events: none;
}

.vp-lightbox-caption {
  font-weight: 500;
  color: #ffffff;
}

.vp-lightbox-hint {
  opacity: 0.82;
}

.vp-lightbox-fade-enter-active,
.vp-lightbox-fade-leave-active {
  transition: opacity 150ms ease;
}

.vp-lightbox-fade-enter-from,
.vp-lightbox-fade-leave-to {
  opacity: 0;
}
</style>
