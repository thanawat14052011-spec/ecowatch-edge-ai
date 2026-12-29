import { IMAGENET_MEAN, IMAGENET_STD, MODEL_INPUT_SIZE } from './species-config.js';

/**
 * Converts RGBA pixel buffer (Uint8ClampedArray / Uint8Array of width * height * 4)
 * into ImageNet-normalized NCHW Float32Array [1, 3, targetSize, targetSize]
 * using center-crop + nearest sampling so preprocessing stays deterministic across both
 * browser Canvas and Node unit tests. The training script's eval transform must show the
 * model the same area: the whole centre square.
 */
export function preprocessRGBA(rgba, width, height, targetSize = MODEL_INPUT_SIZE) {
  if (!rgba || typeof rgba.length !== 'number') {
    throw new TypeError('rgba pixel buffer is required');
  }
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new RangeError('width and height must be positive integers');
  }
  if (!Number.isInteger(targetSize) || targetSize <= 0) {
    throw new RangeError('targetSize must be a positive integer');
  }
  const expectedBytes = width * height * 4;
  if (rgba.length < expectedBytes) {
    throw new RangeError(`rgba buffer too short: expected >= ${expectedBytes}, got ${rgba.length}`);
  }

  // Center square crop bounds
  const cropSide = Math.min(width, height);
  const offsetX = Math.floor((width - cropSide) / 2);
  const offsetY = Math.floor((height - cropSide) / 2);

  const channelStride = targetSize * targetSize;
  const out = new Float32Array(3 * channelStride);

  const scale = cropSide / targetSize;

  for (let y = 0; y < targetSize; y++) {
    const srcY = Math.min(offsetY + cropSide - 1, offsetY + Math.floor((y + 0.5) * scale));
    for (let x = 0; x < targetSize; x++) {
      const srcX = Math.min(offsetX + cropSide - 1, offsetX + Math.floor((x + 0.5) * scale));
      const rgbaIdx = (srcY * width + srcX) * 4;
      const dstIdx = y * targetSize + x;

      const r = rgba[rgbaIdx] / 255.0;
      const g = rgba[rgbaIdx + 1] / 255.0;
      const b = rgba[rgbaIdx + 2] / 255.0;

      out[dstIdx] = (r - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
      out[channelStride + dstIdx] = (g - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
      out[2 * channelStride + dstIdx] = (b - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }
  }

  return {
    data: out,
    dims: [1, 3, targetSize, targetSize],
  };
}

/**
 * Browser helper: extracts RGBA pixels from an HTMLImageElement, HTMLVideoElement,
 * or HTMLCanvasElement using an offscreen canvas resized directly to targetSize.
 */
export function extractCanvasRGBA(sourceElement, targetSize = MODEL_INPUT_SIZE) {
  const srcW = sourceElement.videoWidth || sourceElement.naturalWidth || sourceElement.width;
  const srcH = sourceElement.videoHeight || sourceElement.naturalHeight || sourceElement.height;
  if (!srcW || !srcH) {
    throw new Error('Image/video source has zero dimensions');
  }

  const cropSide = Math.min(srcW, srcH);
  const sx = Math.floor((srcW - cropSide) / 2);
  const sy = Math.floor((srcH - cropSide) / 2);

  const canvas = document.createElement('canvas');
  canvas.width = targetSize;
  canvas.height = targetSize;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high'; // large phone photos shrink about 15 times
  ctx.drawImage(sourceElement, sx, sy, cropSide, cropSide, 0, 0, targetSize, targetSize);

  const imageData = ctx.getImageData(0, 0, targetSize, targetSize);
  return {
    rgba: imageData.data,
    width: targetSize,
    height: targetSize,
  };
}
