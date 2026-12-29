<script setup lang="ts">
import { computed, onMounted, onUnmounted, watch } from 'vue'
import DefaultTheme from 'vitepress/theme'
import { useRoute } from 'vitepress'
import ImageLightbox from './ImageLightbox.vue'
import { useLightbox } from './useLightbox'

const { Layout } = DefaultTheme
const route = useRoute()
const { openImage, close } = useLightbox()

const isNotesPage = computed(() => /(^|\/)notes(\/|$)/.test(route.path))

function handleDocumentClick(event: MouseEvent) {
  const target = event.target
  if (!(target instanceof HTMLImageElement)) return
  if (!target.closest('.vp-doc')) return
  if (target.closest('a, [data-no-zoom]') || target.classList.contains('no-zoom')) return
  const src = target.currentSrc || target.src
  if (!src) return
  openImage(src, target.alt || undefined)
}

watch(() => route.path, close)

onMounted(() => {
  document.addEventListener('click', handleDocumentClick)
})

onUnmounted(() => {
  document.removeEventListener('click', handleDocumentClick)
})
</script>

<template>
  <div :class="['vp-layout-shell', { 'vp-notes-section': isNotesPage }]">
    <Layout>
      <template #doc-before>
        <div
          v-if="isNotesPage"
          class="vp-notes-banner"
          role="note"
          aria-label="扩展笔记标识"
        >
          <span class="vp-notes-badge">NOTES · 扩展笔记</span>
          <span class="vp-notes-desc">独立专题笔记与论文精读，与两册正式专著分列管理</span>
        </div>
      </template>
    </Layout>
    <ClientOnly>
      <ImageLightbox />
    </ClientOnly>
  </div>
</template>
