import { ref } from 'vue'

export type LightboxItem =
  | {
      kind: 'svg'
      html: string
      width: number
      height: number
      alt?: string
    }
  | {
      kind: 'image'
      src: string
      alt?: string
    }

const activeItem = ref<LightboxItem | null>(null)

export function useLightbox() {
  function openSvg(html: string, width: number, height: number, alt?: string) {
    activeItem.value = { kind: 'svg', html, width, height, alt }
  }

  function openImage(src: string, alt?: string) {
    activeItem.value = { kind: 'image', src, alt }
  }

  function close() {
    activeItem.value = null
  }

  return {
    activeItem,
    openSvg,
    openImage,
    close,
  }
}
