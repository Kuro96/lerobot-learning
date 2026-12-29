<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import { useLightbox } from './useLightbox'

const props = defineProps<{ code: string }>()
const { isDark } = useData()
const { openSvg } = useLightbox()
const svg = ref('')
const diagramId = ref('')
const error = ref('')
const svgContainer = ref<HTMLElement | null>(null)
let renderSeq = 0

async function renderDiagram() {
  const seq = ++renderSeq
  try {
    const mermaid = (await import('mermaid')).default
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'loose',
      theme: isDark.value ? 'dark' : 'default',
      flowchart: { useMaxWidth: true, htmlLabels: true },
      sequence: { useMaxWidth: true },
    })
    const source = decodeURIComponent(props.code)
    const id = `mermaid-${Math.random().toString(36).slice(2, 10)}-${seq}`
    const rendered = await mermaid.render(id, source)
    if (seq === renderSeq) {
      svg.value = rendered.svg
      diagramId.value = id
      error.value = ''
    }
  } catch (err) {
    if (seq === renderSeq) {
      error.value = err instanceof Error ? err.message : String(err)
    }
  }
}

function openZoom(event?: MouseEvent) {
  if (!svg.value || !svgContainer.value) return
  if (event) {
    const target = event.target as Element | null
    if (target?.closest('a')) return
    if (window.getSelection()?.toString()) return
  }
  const svgEl = svgContainer.value.querySelector('svg')
  if (!svgEl) return

  const vb = svgEl.viewBox?.baseVal
  const rect = svgEl.getBoundingClientRect()
  const width = vb && vb.width > 0 ? vb.width : rect.width
  const height = vb && vb.height > 0 ? vb.height : rect.height
  if (width <= 0 || height <= 0) return

  const namespacedSvg = diagramId.value
    ? svg.value.replaceAll(diagramId.value, `${diagramId.value}-lb`)
    : svg.value

  openSvg(namespacedSvg, width, height)
}

onMounted(renderDiagram)
watch(isDark, renderDiagram)
</script>

<template>
  <div class="vp-mermaid-wrap" :class="{ 'is-zoomable': Boolean(svg) }">
    <button
      v-if="svg"
      type="button"
      class="vp-mermaid-zoom-btn"
      aria-label="放大查看图表"
      title="点击放大"
      @click.stop="openZoom()"
    >
      <svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">
        <path
          fill="none"
          stroke="currentColor"
          stroke-width="2"
          stroke-linecap="round"
          stroke-linejoin="round"
          d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"
        />
      </svg>
      <span>放大</span>
    </button>
    <div
      v-if="svg"
      ref="svgContainer"
      class="vp-mermaid-svg"
      @click="openZoom"
      v-html="svg"
    />
    <pre v-else-if="error" class="vp-mermaid-error">{{ error }}</pre>
    <div v-else class="vp-mermaid-loading">图表加载中…</div>
  </div>
</template>
