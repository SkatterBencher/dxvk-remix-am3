/*
* Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
#include "rtx/pass/composite/composite_bindings.slangh"

#include "rtx/pass/composite/composite_args.h"
#include "rtx/pass/composite/composite.slangh"

#include "rtx/utility/common.slangh"
#include "rtx/utility/packing.slangh"
#include "rtx/utility/noise.slangh"
#include "rtx/utility/color.slangh"
#include "rtx/utility/froxel.slangh"
#include "rtx/utility/brdf.slangh"
#include "rtx/utility/demodulate_helpers.slangh"
#include "rtx/utility/debug_view_helpers.slangh"
#include "rtx/concept/camera/camera.slangh"
#include "rtx/concept/surface/alpha_blend_surface.slangh"
#include "rtx/utility/geometry_flags.slangh"

#include "rtx/algorithm/volume_composite_helpers.slangh"
#include "rtx/algorithm/accumulate.slangh"
#include "rtx/pass/sparse_rendering/sparse_rendering.slangh"
#include "rtx/pass/sparse_rendering/compact_active_pixels.slangh"

float3 sampleDomeLightTexture(Sampler2D<float3> DomeLight, float3 worldDirection, float4x4 worldToDomeLightTransform)
{
  float3 domeSampleDirection = mul(worldToDomeLightTransform, float4(worldDirection, 0.0f)).xyz;
  float2 sampleUV = cartesianDirectionToLatLongSphere(domeSampleDirection);
  return DomeLight.SampleLevel(sampleUV, 0).xyz;
}

void preCompositeDebugView(uint2 pixelCoordinate)
{
  // Debug views that need to run before the active early-out so they cover every pixel.
  switch(cb.debugViewIdx)
  {
  case DEBUG_VIEW_SPARSE_RENDERING_PIXEL_SAMPLING_RATE:
    storeInDebugView(pixelCoordinate, SparseRenderingPixelSamplingRate[pixelCoordinate]);
    break;
  case DEBUG_VIEW_DENOISED_PRIMARY_INDIRECT_DIFFUSE_RADIANCE:
  case DEBUG_VIEW_DENOISED_PRIMARY_INDIRECT_DIFFUSE_HIT_T:
    if (cb.enableSeparatedDenoisers)
    {
      storeInDebugView(pixelCoordinate, PrimaryIndirectDiffuseRadianceHitDistance[pixelCoordinate]);
    }
    break;
  case DEBUG_VIEW_DENOISED_PRIMARY_INDIRECT_SPECULAR_RADIANCE:
  case DEBUG_VIEW_DENOISED_PRIMARY_INDIRECT_SPECULAR_HIT_T:
    if (cb.enableSeparatedDenoisers)
    {
      storeInDebugView(pixelCoordinate, PrimaryIndirectSpecularRadianceHitDistance[pixelCoordinate]);
    }
    break;

  case DEBUG_VIEW_SPARSE_RENDERING_ACTIVE_PIXELS_OUTPUT_SCALE:
  {
    const float rate = SparseRenderingPixelSamplingRate[pixelCoordinate];
    storeInDebugView(pixelCoordinate, rate > 0.f ? 1.0 / rate : 0.f);
    break;
  }

  case DEBUG_VIEW_SPARSE_RENDERING_ACTIVE_PIXELS_MASK:
  {
    if (isActivePixelFromMask(SparseRenderingActivePixelMask, pixelCoordinate))
    {
      storeInDebugView(pixelCoordinate, 1.0);
    }
    break;
  }

  case DEBUG_VIEW_NAN:
  {
    bool isValid = true;
    // DEBUG_VIEW_SPARSE_RENDERING_PIXEL_SAMPLING_RATE / _ACTIVE_PIXELS_OUTPUT_SCALE
    isValid &= isValidValue(SparseRenderingPixelSamplingRate[pixelCoordinate]);
    // DEBUG_VIEW_SPARSE_RENDERING_ACTIVE_PIXELS_MASK
    isValid &= isValidValue(float(isActivePixelFromMask(SparseRenderingActivePixelMask, pixelCoordinate)));

    accumulateInDebugViewAnd(pixelCoordinate, isValid);
    break;
  }
  }
}

void updateAlphaBlendDebugView(
  uint2 pixelCoordinate,
  AlphaBlendSurface surface)
{
  // Output Debug Information
  switch(cb.debugViewIdx)
  {
  case DEBUG_VIEW_STOCHASTIC_ALPHA_BLEND_COLOR:
    storeInDebugView(pixelCoordinate, surface.isValid() ? surface.color.rgb : f16vec3(1,0,1));
    break;
  case DEBUG_VIEW_STOCHASTIC_ALPHA_BLEND_NORMAL:
    storeInDebugView(pixelCoordinate, surface.isValid() ? surface.normal : f16vec3(0));
    break;
  case DEBUG_VIEW_STOCHASTIC_ALPHA_BLEND_GEOMETRY_HASH:
    storeInDebugView(pixelCoordinate, r5g6b5ToColor(surface.geometryHash));
    break;    
  case DEBUG_VIEW_STOCHASTIC_ALPHA_BLEND_BACKGROUND_TRANSPARENCY:
    storeInDebugView(pixelCoordinate, surface.backgroundTransparency);
    break;
  }
}

void postCompositeDebugView(
  uint2 pixelCoordinate,
  GeometryFlags geometryFlags,
  bool pixelIsActive)
{
  // Output Debug Information
  switch(cb.debugViewIdx)
  {
  case DEBUG_VIEW_GEOMETRY_FLAGS_FIRST_SAMPLED_LOBE_IS_SPECULAR:
    storeInDebugView(pixelCoordinate, geometryFlags.firstSampledLobeIsSpecular);
    break;
  case DEBUG_VIEW_RAY_RECONSTRUCTION_HIT_DISTANCE:
    if (cb.writeRayReconstructionHitDistance)
    {
      storeInDebugView(pixelCoordinate, RayReconstructionHitDistanceOutput[pixelCoordinate] / 1000.0);
    }
    break;
  case DEBUG_VIEW_SPARSE_RENDERING_ACTIVE_THREADS:
    if (pixelIsActive)
    {
      storeInDebugView(pixelCoordinate, 1.0);
    }
    break;

  case DEBUG_VIEW_NAN:
  {
    bool isValid = true;
    // DEBUG_VIEW_GEOMETRY_FLAGS_FIRST_SAMPLED_LOBE_IS_SPECULAR
    isValid &= isValidValue(float(geometryFlags.firstSampledLobeIsSpecular));
    // DEBUG_VIEW_RAY_RECONSTRUCTION_HIT_DISTANCE
    if (cb.writeRayReconstructionHitDistance)
    {
      isValid &= isValidValue(RayReconstructionHitDistanceOutput[pixelCoordinate]);
    }

    accumulateInDebugViewAnd(pixelCoordinate, isValid);
    break;
  }
  }
}

// Loads the secondary (PSR) radiance contribution. RR consumes the raw combined signal directly;
// other upscalers retain the NRD unpack and remodulation path.
vec3 loadSecondaryRadiance(
  uint2 pixelCoordinate,
  GeometryFlags geometryFlags,
  vec3 secondaryAlbedo,
  vec3 secondarySpecularAlbedo,
  vec3 secondaryAttenuation)
{
  if (!geometryFlags.secondarySurfaceMask)
  {
    return vec3(0);
  }

  vec3 secondaryCombinedDiffuseRadiance = SecondaryCombinedDiffuseRadianceHitDistance[pixelCoordinate].xyz;
  vec3 secondaryCombinedSpecularRadiance = SecondaryCombinedSpecularRadianceHitDistance[pixelCoordinate].xyz;

  if (!cb.compositeSecondaryCombinedDiffuse)
  {
    secondaryCombinedDiffuseRadiance = vec3(0);
  }
  if (!cb.compositeSecondaryCombinedSpecular)
  {
    secondaryCombinedSpecularRadiance = vec3(0);
  }

  if (cb.useRayReconstruction)
  {
    return (secondaryCombinedDiffuseRadiance + secondaryCombinedSpecularRadiance) * secondaryAttenuation;
  }

  unpackDenoiserRadiance(secondaryCombinedDiffuseRadiance, cb.secondaryCombinedDenoiser);
  unpackDenoiserRadiance(secondaryCombinedSpecularRadiance, cb.secondaryCombinedDenoiser);

  return (secondaryCombinedDiffuseRadiance * secondaryAlbedo +
          secondaryCombinedSpecularRadiance * secondarySpecularAlbedo) * secondaryAttenuation;
}

// Loads, combines, and remodulates the primary direct + indirect radiance contribution.
// Caller must gate this on pixelIsActive — the radiance inputs are only valid on active pixels.
vec3 loadPrimaryRadiance(
  uint2 pixelCoordinate,
  vec3 primaryAlbedo,
  vec3 primarySpecularAlbedo,
  vec3 primaryAttenuation,
  float perceptualRoughness,
  bool primaryMiss)
{
  // In combined-denoiser mode the indirect radiance is combined in the direct buffer.
  vec3 primaryDirectDiffuseRadiance = PrimaryDirectDiffuseRadianceHitDistance[pixelCoordinate].xyz;
  vec3 primaryDirectSpecularRadiance = PrimaryDirectSpecularRadianceHitDistance[pixelCoordinate].xyz;

  unpackDenoiserRadiance(primaryDirectDiffuseRadiance, cb.primaryDirectDenoiser);
  unpackDenoiserRadiance(primaryDirectSpecularRadiance, cb.primaryDirectDenoiser);

  vec3 primaryIndirectDiffuseRadiance = vec3(0);
  vec3 primaryIndirectSpecularRadiance = vec3(0);

  if (cb.enableSeparatedDenoisers)
  {
    if (cb.usePostFilter)
    {
      primaryIndirectDiffuseRadiance = applyPostFilter(PrimaryIndirectDiffuseRadianceHitDistance, pixelCoordinate, cb.primaryIndirectDenoiser);
      primaryIndirectSpecularRadiance = applyPostFilter(PrimaryIndirectSpecularRadianceHitDistance, pixelCoordinate, cb.primaryIndirectDenoiser);
    }
    else
    {
      primaryIndirectDiffuseRadiance = PrimaryIndirectDiffuseRadianceHitDistance[pixelCoordinate].xyz;
      primaryIndirectSpecularRadiance = PrimaryIndirectSpecularRadianceHitDistance[pixelCoordinate].xyz;

      unpackDenoiserRadiance(primaryIndirectDiffuseRadiance, cb.primaryIndirectDenoiser);
      unpackDenoiserRadiance(primaryIndirectSpecularRadiance, cb.primaryIndirectDenoiser);
    }
  }

  if (!cb.compositePrimaryDirectDiffuse)
  {
    primaryDirectDiffuseRadiance = vec3(0);
  }
  if (!cb.compositePrimaryDirectSpecular)
  {
    primaryDirectSpecularRadiance = vec3(0);
  }
  if (!cb.compositePrimaryIndirectDiffuse)
  {
    primaryIndirectDiffuseRadiance = vec3(0);
  }
  if (!cb.compositePrimaryIndirectSpecular)
  {
    primaryIndirectSpecularRadiance = vec3(0);
  }

  vec2 bsdfFactor = cb.enableRtxdi ? BSDFFactor[pixelCoordinate].xy : vec2(1);
  vec2 bsdfFactor2 = cb.enableReSTIRGI ? BSDFFactor2[pixelCoordinate].xy : vec2(1);

  if (cb.enhanceAlbedo && cb.enableReSTIRGI)
  {
    // Note: this is not a reachable path when Sparse Rendering is enabled (bsdfFactor2.x == 1.0f),
    // since only NRC path is supported. Otherwise, this would have to be done for inactive pixels as well.
    PrimaryAlbedo[pixelCoordinate].xyz = primaryAlbedo * sqrt(bsdfFactor2.x);
  }

  vec3 primaryCombinedDiffuseRadiance;
  vec3 primaryCombinedSpecularRadiance;

  if (cb.enableSeparatedDenoisers)
  {
    primaryCombinedDiffuseRadiance = primaryDirectDiffuseRadiance * bsdfFactor.x + primaryIndirectDiffuseRadiance * bsdfFactor2.x;
    primaryCombinedSpecularRadiance = primaryDirectSpecularRadiance * bsdfFactor.y + primaryIndirectSpecularRadiance * bsdfFactor2.y;
  }
  else
  {
    bsdfFactor.x = clamp(bsdfFactor.x, 0.7f, 1.3f);
    bsdfFactor = 0.5f * (bsdfFactor + bsdfFactor2);
    primaryCombinedDiffuseRadiance = primaryDirectDiffuseRadiance * bsdfFactor.x;
    primaryCombinedSpecularRadiance = primaryDirectSpecularRadiance * bsdfFactor.y;
  }

  float roughnessFactor = 1.0f;
  if (cb.demodulateRoughness)
  {
    roughnessFactor = getRoughnessDemodulationFactor(perceptualRoughness, cb.roughnessDemodulationOffset);
  }

  vec3 remodulatedTotalPrimaryRadiance =
    (primaryCombinedDiffuseRadiance * primaryAlbedo +
     primaryCombinedSpecularRadiance * primarySpecularAlbedo / roughnessFactor) * primaryAttenuation;

  if (cb.enableReSTIRGI)
  {
    float specularWeight = pow(perceptualRoughness, cb.pixelHighlightReuseStrength);
    LastFinalOutput[pixelCoordinate] = primaryMiss
      ? vec4(0)
      : vec4(primaryIndirectDiffuseRadiance, calcBt709Luminance(primaryIndirectSpecularRadiance) / roughnessFactor * specularWeight);
  }

  return primaryMiss ? cb.clearColorFinalColor : remodulatedTotalPrimaryRadiance;
}

void loadInputRadiance(
  uint2 pixelCoordinate,
  GeometryFlags geometryFlags,
  bool pixelIsActive,
  vec3 primaryAlbedo,
  vec3 primarySpecularAlbedo,
  vec3 primaryAttenuation,
  vec3 secondaryAlbedo,
  vec3 secondarySpecularAlbedo,
  vec3 secondaryAttenuation,
  float perceptualRoughness,
  bool primaryMiss,
  out vec3 sharedRadiance,
  out vec3 remodulatedTotalPrimaryRadiance,
  out vec3 remodulatedTotalSecondaryRadiance)
{
  sharedRadiance = vec3(SharedRadianceRG[pixelCoordinate].xy, SharedRadianceB[pixelCoordinate]);

  // Secondary always runs on PSR pixels (independent of active-pixel mask) so RR particle
  // layer matches SR-off behavior.
  remodulatedTotalSecondaryRadiance = loadSecondaryRadiance(
    pixelCoordinate, geometryFlags,
    secondaryAlbedo, secondarySpecularAlbedo, secondaryAttenuation);

  remodulatedTotalPrimaryRadiance = vec3(0);
  if (pixelIsActive)
  {
    remodulatedTotalPrimaryRadiance = loadPrimaryRadiance(
      pixelCoordinate,
      primaryAlbedo, primarySpecularAlbedo, primaryAttenuation,
      perceptualRoughness, primaryMiss);
  }
}

vec3 integrateVolumetricTransmittance(
  inout RNG randomState,
  const VolumeArgs volumeArgs,
  const float timeMS,
  const bool primaryMiss,
  const vec3 startPosition,
  const float hitDistance,
  const vec3 viewDir)
{
  if (!volumeArgs.enable)
  {
    return vec3(1.0f);
  }

  const VolumeDefinitionCamera camera = volumeArgs.cameras[froxelVolumeMain];
  float maxPathDistance = primaryMiss
    ? volumeArgs.froxelMaxDistance
    : hitDistance - (volumeArgs.froxelMaxDistance / volumeArgs.froxelDepthSlices) * volumeArgs.depthOffset;
  maxPathDistance = clamp(maxPathDistance, 0.0f, volumeArgs.froxelMaxDistance);

  const vec3 targetPosition = startPosition + viewDir * maxPathDistance;
  const vec3 startPositionTranslated = worldToTranslatedWorld(camera, startPosition);
  const vec3 targetPositionTranslated = worldToTranslatedWorld(camera, targetPosition);
  const vec3 targetVector = targetPositionTranslated - startPositionTranslated;
  const uint numSteps = volumeArgs.froxelDepthSlices / 4;

  vec3 previousTranslatedWorldPosition = startPositionTranslated;
  vec3 accumulatedTransmittance = vec3(1.0f);

  for (uint z = 0; z < numSteps; z++)
  {
    const float t = (float(z + 1) + getNextSampleBlueNoise(randomState)) / float(numSteps + 1);
    const float nonlinearT = pow(t, volumeArgs.froxelDepthSliceDistributionExponent);
    const vec3 currentTranslatedWorldPosition = startPositionTranslated + targetVector * nonlinearT;
    const float stepSize = length(currentTranslatedWorldPosition - previousTranslatedWorldPosition);
    const float density = sampleDensityField(
      volumeArgs,
      camera,
      previousTranslatedWorldPosition,
      currentTranslatedWorldPosition,
      stepSize,
      timeMS);

    accumulatedTransmittance *= calcVolumetricAttenuation(
      volumeArgs,
      camera,
      false,
      stepSize,
      previousTranslatedWorldPosition,
      viewDir,
      density);
    previousTranslatedWorldPosition = currentTranslatedWorldPosition;
  }

  if (primaryMiss)
  {
    accumulatedTransmittance *= calcVolumetricAttenuation(
      volumeArgs, camera, true, 0.0f, previousTranslatedWorldPosition, viewDir);
  }
  else if (hitDistance > volumeArgs.froxelMaxDistance)
  {
    accumulatedTransmittance *= calcVolumetricAttenuation(
      volumeArgs,
      camera,
      false,
      hitDistance - volumeArgs.froxelMaxDistance,
      previousTranslatedWorldPosition,
      viewDir);
  }

  return accumulatedTransmittance;
}

#define PNANOVDB_HLSL
#define PNANOVDB_ADDRESS_32
#include "rtx/external/PNanoVDB.h"

// Session 14 (AquaMark3): NVIDIA Flow 2 smoke (rtx.flow.*). The simulated density comes as a NanoVDB float grid (FlowSmoke, read with
// PNanoVDB). Ray-marched between the camera and the first surface, only inside the grid's bounds. Lit by the sun with the smoke's shadow
// on itself (a few steps towards the sun), plus a shade term for the side the sun does not reach. Applied before the mist, so mist in
// front of the smoke still covers it.
float smokeDensityAt(pnanovdb_grid_handle_t grid, inout pnanovdb_readaccessor_t acc, vec3 worldPosition)
{
  const pnanovdb_vec3_t index = pnanovdb_grid_world_to_indexf(FlowSmoke, grid, worldPosition) - 0.5f;
  const pnanovdb_coord_t base = pnanovdb_coord_t(floor(index));
  const vec3 f = index - vec3(base);
  float v[8];
  for (int i = 0; i < 8; i++)
  {
    const pnanovdb_coord_t ijk = base + pnanovdb_coord_t(i & 1, (i >> 1) & 1, (i >> 2) & 1);
    v[i] = pnanovdb_read_float(FlowSmoke, pnanovdb_readaccessor_get_value_address(PNANOVDB_GRID_TYPE_FLOAT, FlowSmoke, acc, ijk));
  }
  const float x0 = lerp(lerp(v[0], v[1], f.x), lerp(v[2], v[3], f.x), f.y);
  const float x1 = lerp(lerp(v[4], v[5], f.x), lerp(v[6], v[7], f.x), f.y);
  return max(lerp(x0, x1, f.z), 0.0f);
}

uint smokeHash(uint v)
{
  v = v * 747796405u + 2891336453u;
  const uint w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
  return (w >> 22u) ^ w;
}

// Value noise in [0, 1], smooth (trilinear with smoothstep weights)
float smokeValueNoise(vec3 p)
{
  const vec3 c = floor(p);
  vec3 f = p - c;
  f = f * f * (3.0f - 2.0f * f);
  const int3 i = int3(c);
  float v[8];
  for (int k = 0; k < 8; k++)
  {
    const int3 q = i + int3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    v[k] = float(smokeHash(uint(q.x) * 73856093u ^ smokeHash(uint(q.y) * 19349663u ^ smokeHash(uint(q.z) * 83492791u))) & 0xFFFFu) / 65535.0f;
  }
  const float x0 = lerp(lerp(v[0], v[1], f.x), lerp(v[2], v[3], f.x), f.y);
  const float x1 = lerp(lerp(v[4], v[5], f.x), lerp(v[6], v[7], f.x), f.y);
  return lerp(x0, x1, f.z);
}

// Two octaves, drifting slowly so the detail curls instead of standing still
float smokeDetailNoise(vec3 p, float time)
{
  const float scale = 1.0f / cb.volumeArgs.smokeDetailScale;
  const vec3 drift = vec3(0.31f, -0.23f, 0.17f) * time;
  return 0.65f * smokeValueNoise((p + drift * cb.volumeArgs.smokeDetailScale) * scale)
       + 0.35f * smokeValueNoise((p - drift * 1.7f * cb.volumeArgs.smokeDetailScale) * (scale * 2.3f));
}

float applySmokeShape(float raw, vec3 p, float time)
{
  if (raw <= 0.0f)
  {
    return 0.0f;
  }
  // detail: thin parts are eaten away by the noise, dense cores keep their mass
  const float n = cb.volumeArgs.smokeDetail > 0.0f ? smokeDetailNoise(p, time) : 0.5f;
  const float shaped = raw * lerp(1.0f, 0.3f + 1.4f * n, cb.volumeArgs.smokeDetail);
  // threshold: the thin veil counts as nothing, everything above it proportionally more
  const float t = cb.volumeArgs.smokeThreshold;
  return max(shaped - t, 0.0f) / max(1.0f - t, 0.05f);
}

// Bounds of one Flow grid in world space (axis aligned: scale and offset only)
void flowGridBounds(pnanovdb_grid_handle_t grid, out vec3 boxMin, out vec3 boxMax)
{
  const pnanovdb_root_handle_t root = pnanovdb_tree_get_root(FlowSmoke, pnanovdb_grid_get_tree(FlowSmoke, grid));
  const vec3 a = pnanovdb_grid_index_to_worldf(FlowSmoke, grid, vec3(pnanovdb_root_get_bbox_min(FlowSmoke, root)));
  const vec3 b = pnanovdb_grid_index_to_worldf(FlowSmoke, grid, vec3(pnanovdb_root_get_bbox_max(FlowSmoke, root) + 1));
  boxMin = min(a, b);
  boxMax = max(a, b);
}

// Colour of fire from cool (0) to hot (1): dark red, orange, yellow-white
vec3 fireRamp(float x)
{
  const vec3 red = vec3(0.9f, 0.12f, 0.02f);
  const vec3 orange = vec3(1.0f, 0.42f, 0.07f);
  const vec3 yellow = vec3(1.0f, 0.78f, 0.38f);
  return x < 0.5f ? lerp(red, orange, x * 2.0f) : lerp(orange, yellow, x * 2.0f - 1.0f);
}

void applySmoke(inout RNG randomState, vec3 origin, vec3 direction, float distance, inout vec3 inscatter, inout vec3 attenuation)
{
  if (cb.volumeArgs.smokeEnabled == 0)
  {
    return;
  }
  pnanovdb_grid_handle_t grid;
  grid.address.byte_offset = 0;
  const pnanovdb_root_handle_t root = pnanovdb_tree_get_root(FlowSmoke, pnanovdb_grid_get_tree(FlowSmoke, grid));
  vec3 boxMin, boxMax;
  flowGridBounds(grid, boxMin, boxMax);
  // Temperature grid (fire), stored after the smoke grid in the same buffer
  const bool hasTemperature = cb.volumeArgs.flowTemperatureEnabled != 0;
  pnanovdb_grid_handle_t tgrid;
  tgrid.address.byte_offset = cb.volumeArgs.flowTemperatureOffset;
  if (hasTemperature)
  {
    vec3 tMin, tMax;
    flowGridBounds(tgrid, tMin, tMax);
    boxMin = min(boxMin, tMin);
    boxMax = max(boxMax, tMax);
  }
  const vec3 safeDirection = vec3(abs(direction.x) > 1.0e-6f ? direction.x : 1.0e-6f,
                                  abs(direction.y) > 1.0e-6f ? direction.y : 1.0e-6f,
                                  abs(direction.z) > 1.0e-6f ? direction.z : 1.0e-6f);
  const vec3 invDirection = 1.0f / safeDirection;
  const vec3 tA = (boxMin - origin) * invDirection;
  const vec3 tB = (boxMax - origin) * invDirection;
  const vec3 tNear = min(tA, tB);
  const vec3 tFar = max(tA, tB);
  const float t0 = max(max(max(tNear.x, tNear.y), tNear.z), 0.0f);
  const float t1 = min(min(min(tFar.x, tFar.y), tFar.z), distance);
  if (t0 >= t1)
  {
    return;
  }

  pnanovdb_readaccessor_t acc;
  pnanovdb_readaccessor_init(acc, root);
  pnanovdb_readaccessor_t tacc;
  if (hasTemperature)
  {
    pnanovdb_readaccessor_init(tacc, pnanovdb_tree_get_root(FlowSmoke, pnanovdb_grid_get_tree(FlowSmoke, tgrid)));
  }
  const uint steps = min(uint(ceil((t1 - t0) / cb.volumeArgs.smokeStepSize)), 160u);
  const float stepLength = (t1 - t0) / float(steps);
  const float jitter = getNextSampleBlueNoise(randomState);
  const vec3 sun = cb.volumeArgs.beamDirection;    // towards the sun, normalized on the CPU
  const float shadowStep = 3.0f * cb.volumeArgs.smokeStepSize;
  const float time = float(cb.timeSinceStartMS) * 0.001f;
  const float threshold = cb.volumeArgs.smokeThreshold;
  const float thresholdScale = 1.0f / max(1.0f - threshold, 0.05f);
  // Forward scattering (Henyey-Greenstein, g = 0.6, averages to 1): smoke glows when the sun is behind it
  const float g = 0.6f;
  const float cosAngle = dot(direction, sun);
  const float hg = (1.0f - g * g) / pow(max(1.0f + g * g - 2.0f * g * cosAngle, 1.0e-4f), 1.5f);
  const float phase = lerp(1.0f, hg, cb.volumeArgs.smokeForward);
  const float fireRange = max(cb.volumeArgs.fireFull - cb.volumeArgs.fireStart, 0.01f);
  float transmittance = 1.0f;
  vec3 light = vec3(0.0f);
  for (uint i = 0; i < steps; i++)
  {
    const vec3 p = origin + direction * (t0 + (float(i) + jitter) * stepLength);
    const float density = applySmokeShape(smokeDensityAt(grid, acc, p), p, time) * cb.volumeArgs.smokeDensity;
    const float temperature = hasTemperature ? smokeDensityAt(tgrid, tacc, p) : 0.0f;
    // Fire: hot gas gives off light of its own
    const float fire = saturate((temperature - cb.volumeArgs.fireStart) / fireRange);
    if (fire > 0.0f)
    {
      light += transmittance * fireRamp(fire) * (fire * cb.volumeArgs.fireIntensity * 0.1f * stepLength);
    }
    if (density <= 1.0e-5f)
    {
      continue;
    }
    // Smoke between this point and the sun (4 steps, growing)
    float shadowDepth = 0.0f;
    float s = 0.0f;
    for (uint k = 0; k < 4; k++)
    {
      const float len = shadowStep * float(1u << k);
      s += len;
      shadowDepth += max(smokeDensityAt(grid, acc, p + sun * (s - 0.5f * len)) - threshold, 0.0f) * thresholdScale * len;
    }
    const float sunVisible = exp(-shadowDepth * cb.volumeArgs.smokeDensity * cb.volumeArgs.smokeShadow);
    // Light from above (the water surface): dense cores get less of it
    float upDepth = 0.0f;
    if (cb.volumeArgs.smokeAmbientOcclusion > 0.0f)
    {
      upDepth = max(smokeDensityAt(grid, acc, p + vec3(0.0f, 0.0f, 6.0f)) - threshold, 0.0f) * 9.0f
              + max(smokeDensityAt(grid, acc, p + vec3(0.0f, 0.0f, 20.0f)) - threshold, 0.0f) * 20.0f;
      upDepth *= thresholdScale;
    }
    const float ambientVisible = exp(-upDepth * cb.volumeArgs.smokeDensity * cb.volumeArgs.smokeAmbientOcclusion);
    const float shade = cb.volumeArgs.smokeShade;
    vec3 lit = cb.volumeArgs.smokeColor * ((1.0f - shade) * sunVisible * phase + shade * ambientVisible);
    // Warm smoke is lit orange from inside by the fire
    if (temperature > 0.0f && cb.volumeArgs.fireSmokeGlow > 0.0f)
    {
      const float warm = saturate(temperature / max(cb.volumeArgs.fireFull, 0.01f));
      lit += fireRamp(warm) * (warm * warm * cb.volumeArgs.fireSmokeGlow);
    }
    const float stepOpacity = 1.0f - exp(-density * stepLength);
    light += transmittance * stepOpacity * lit;
    transmittance *= 1.0f - stepOpacity;
    if (transmittance < 0.01f)
    {
      break;
    }
  }
  // Whatever lies behind the smoke (surface light and earlier volumetrics) is dimmed by it
  inscatter = inscatter * transmittance + light;
  attenuation *= transmittance;
}

// Session 14 (AquaMark3): low mist over the seabed. The game blends a fog table by camera height, object height and distance over
// everything; it is the line-of-sight integral of a density that only depends on height (logistic profile, fits the table).
// Only the part of the ray inside the mist layer is integrated; the clear water in front of it swallows its light.
void applyMist(vec3 origin, vec3 direction, float distance, inout vec3 inscatter, inout vec3 attenuation)
{
  if (cb.volumeArgs.mistDensity <= 0.0f)
  {
    return;
  }
  const float k = cb.volumeArgs.mistFalloff;
  const float top = cb.volumeArgs.mistHeight + 5.0f * k; // density below 1% above this
  // Part [t0, t1] of the ray below the top of the layer
  float t0 = 0.0f;
  float t1 = distance;
  const float above = origin.z - top;
  if (above > 0.0f)
  {
    if (direction.z >= -1.0e-5f)
    {
      return;
    }
    t0 = above / -direction.z;
  }
  else if (direction.z > 1.0e-5f)
  {
    t1 = min(t1, above / -direction.z);
  }
  if (t0 >= t1)
  {
    return;
  }
  const uint steps = 16;
  float transmittance = 1.0f;                                              // mist only
  float water = exp(-cb.volumeArgs.mistWaterAbsorption * t0);              // light lost in clear water up to this point
  float light = 0.0f;
  float previous = t0;
  for (uint i = 0; i < steps; i++)
  {
    const float f = float(i + 1) / float(steps);
    const float current = t0 + (t1 - t0) * f * f;                          // finer steps near the start
    const float middle = 0.5f * (previous + current);
    const float stepLength = current - previous;
    const float profile = 1.0f / (1.0f + exp((origin.z + direction.z * middle - cb.volumeArgs.mistHeight) / k));
    // The game leaves the foreground clear
    const float density = cb.volumeArgs.mistDensity * profile * middle / (middle + cb.volumeArgs.mistNearFade + 1.0e-3f);
    const float stepTransmittance = exp(-density * stepLength);
    water *= exp(-cb.volumeArgs.mistWaterAbsorption * (1.0f - profile) * stepLength);
    light += transmittance * (1.0f - stepTransmittance) * water;
    transmittance *= stepTransmittance;
    previous = current;
  }
  // The game blends its fog in display (gamma) space, so thin mist is far darker than a linear blend: 0.02 -> 0.007, 0.3 -> 0.17.
  // The second term keeps long paths along the layer (horizon) from turning into a bright band.
  light = light * light / (light + 0.06f);
  light = light / (1.0f + light / 0.6f);
  inscatter = inscatter * lerp(1.0f, transmittance, 0.5f) + cb.volumeArgs.mistColor * light;
  attenuation *= transmittance;
}

// Session 14 (AquaMark3): sun beams in the water. The game fakes them with tall flat quads. Here the light is constant along the beam direction and
// varies across it: one soft beam per cell (random place, width and brightness, slow shimmer), in loose groups, integrated along the view ray.
// Previewed offline on recorded frames before it was written.
uint beamHash(uint v)
{
  v = v * 747796405u + 2891336453u;
  const uint w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
  return (w >> 22u) ^ w;
}

float beamLayer(vec2 uv, float time)
{
  const vec2 cell = floor(uv);
  float sum = 0.0f;
  for (int oy = -1; oy <= 1; ++oy)
  {
    for (int ox = -1; ox <= 1; ++ox)
    {
      const uint h = beamHash(uint(int(cell.x) + ox) ^ beamHash(uint(int(cell.y) + oy)));
      const uint g = beamHash(h);
      const vec4 r = vec4(float(h & 0xFFFFu), float(h >> 16u), float(g & 0xFFFFu), float(g >> 16u)) / 65536.0f;
      const vec2 center = cell + vec2(float(ox), float(oy)) + 0.5f + 0.38f * sin(6.2831853f * r.xy + time * vec2(0.21f, 0.17f));
      const float radius = 0.07f + 0.16f * r.z * r.z;
      const float brightness = pow(saturate((r.w - 0.4f) / 0.6f), 1.3f) * (0.65f + 0.35f * sin(time * (0.5f + r.z) + 6.2831853f * r.x));
      const vec2 d = center - uv;
      sum += brightness * exp(-dot(d, d) / (radius * radius));
    }
  }
  return sum;
}

// Session 14 (AquaMark3): the game's bubbles as small ray-traced spheres (rtx.bubbles.*): a bright rim, a glint of the sun and of the
// water surface, the mist of their own distance in front of them; they dim what lies behind them a little (mostly at the rim).
void applyBubbles(vec3 origin, vec3 direction, float distance, inout vec3 inscatter, inout vec3 attenuation)
{
  if (cb.bubbleCount == 0)
  {
    return;
  }
  const vec3 sun = cb.volumeArgs.beamDirection; // towards the light, normalized on the CPU
  const vec3 up = vec3(0.0f, 0.0f, 1.0f);
  for (uint i = 0; i < cb.bubbleCount; i++)
  {
    // Bounding sphere of the particle's cluster first
    const vec4 cluster = cb.bubbles[i];
    {
      const vec3 oc = origin - cluster.xyz;
      const float b = dot(oc, direction);
      const float h = b * b - (dot(oc, oc) - cluster.w * cluster.w);
      if (h <= 0.0f || -b + sqrt(h) <= 0.0f || -b - sqrt(h) >= distance)
      {
        continue;
      }
    }
    // Fixed pattern per particle, seeded from its horizontal position (bubbles rise straight up)
    const uint seed = smokeHash(uint(int(floor(cluster.x * 2.0f))) * 73856093u ^ uint(int(floor(cluster.y * 2.0f))) * 19349663u);
    for (uint k = 0; k < cb.bubbleClusterCount; k++)
    {
    const uint h1 = smokeHash(seed + k * 2654435761u);
    const uint h2 = smokeHash(h1 ^ 0x9e3779b9u);
    const vec3 offset = vec3(float(h1 & 1023u), float((h1 >> 10) & 1023u), float((h1 >> 20) & 1023u)) / 511.5f - 1.0f;
    const float subRadius = cluster.w * cb.bubbleSubSize * (0.6f + 0.7f * float(h2 & 255u) / 255.0f);
    const vec4 sphere = vec4(cluster.xyz + offset * (cluster.w - subRadius) * cb.bubbleSpread, subRadius);
    const vec3 oc = origin - sphere.xyz;
    const float b = dot(oc, direction);
    const float c = dot(oc, oc) - sphere.w * sphere.w;
    const float h = b * b - c;
    if (h <= 0.0f)
    {
      continue;
    }
    const float t = -b - sqrt(h);
    if (t <= 0.0f || t >= distance)
    {
      continue;
    }
    const vec3 n = (origin + direction * t - sphere.xyz) / sphere.w;
    const float facing = saturate(dot(n, -direction));
    const float rim = (1.0f - facing) * (1.0f - facing) * (1.0f - facing);
    const vec3 r = reflect(direction, n);
    const float glint = pow(saturate(dot(r, sun)), 48.0f) + 0.25f * pow(saturate(dot(r, up)), 6.0f);
    const float a = cb.bubbleAlpha[i].x;
    // Refraction: an air bubble in water bends the view outwards, so its inside shows a shrunk, shifted image of what lies behind.
    // FinalOutput still holds the previous frame's picture there (or this frame's where it is already written), so the point is
    // projected with the previous frame's camera.
    if (cb.bubbleRefraction > 0.0f)
    {
      const vec3 bent = refract(direction, n, 1.33f);
      if (dot(bent, bent) > 0.0f)
      {
        const vec3 seenPoint = origin + direction * t + bent * clamp(distance - t, 1.0f, 60.0f);
        const vec2 uv = cameraNDCToScreenUV(cb.camera, cameraWorldPosToPrevNDC(cb.camera, seenPoint));
        if (all(uv > vec2(0.0f)) && all(uv < vec2(1.0f)))
        {
          uint width, height;
          FinalOutput.GetDimensions(width, height);
          const vec3 seen = FinalOutput[ivec2(uv * vec2(width, height))].rgb;
          const float weight = cb.bubbleRefraction * a * facing;
          inscatter = inscatter * (1.0f - weight) + seen * weight;
          attenuation *= 1.0f - weight;
        }
      }
    }
    vec3 mistInscatter = vec3(0.0f);
    vec3 mistAttenuation = vec3(1.0f);
    applyMist(origin, direction, t, mistInscatter, mistAttenuation);
    const vec3 light = cb.bubbleColor * (cb.bubbleRim * rim + cb.bubbleHighlight * glint) * a;
    const float cover = cb.bubbleOpacity * a * (0.3f + 0.7f * rim);
    inscatter = inscatter * (1.0f - cover) + light * mistAttenuation;
    attenuation *= 1.0f - cover;
    }
  }
}

void applyBeams(inout RNG randomState, vec3 origin, vec3 direction, float distance, inout vec3 inscatter)
{
  if (cb.volumeArgs.beamIntensity <= 0.0f)
  {
    return;
  }
  const vec3 beam = cb.volumeArgs.beamDirection; // towards the light, normalized on the CPU
  const vec3 tangent = normalize(cross(vec3(0.0f, 1.0f, 0.0f), beam));
  const vec3 bitangent = cross(beam, tangent);
  const float invScale = 1.0f / cb.volumeArgs.beamScale;
  const vec2 uvStart = vec2(dot(origin, tangent), dot(origin, bitangent)) * invScale;
  const vec2 uvStep = vec2(dot(direction, tangent), dot(direction, bitangent)) * invScale;
  const float time = float(cb.timeSinceStartMS) * 0.001f;
  const float end = min(distance, 800.0f);
  const float jitter = getNextSampleBlueNoise(randomState);
  const uint steps = 48;
  float light = 0.0f;
  float previous = 0.0f;
  for (uint i = 0; i < steps; i++)
  {
    const float f = float(i + 1) / float(steps);
    const float current = end * f * sqrt(f);
    const float t = lerp(previous, current, jitter);
    const vec2 uv = uvStart + uvStep * t;
    const float group = 0.5f + 0.5f * sin(uv.x * 0.71f + 1.7f * sin(uv.y * 0.47f)) * sin(uv.y * 0.63f + 1.3f * sin(uv.x * 0.41f));
    const float pattern = (beamLayer(uv, time) + 0.5f * beamLayer(uv * 2.3f + vec2(13.1f, -7.7f), time * 1.3f)) * (0.25f + 1.5f * group * group);
    const float height = clamp((origin.z + direction.z * t - 90.0f) / 260.0f, 0.12f, 1.0f); // brighter towards the surface
    const float nearFade = t / (t + 140.0f);                                                // no spotlight right in front of the camera
    light += pattern * height * nearFade * nearFade * exp(-0.003f * t) * (current - previous);
    previous = current;
  }
  const float towards = saturate(dot(direction, beam));
  inscatter += cb.volumeArgs.beamColor * (cb.volumeArgs.beamIntensity * light * (0.55f + 1.1f * towards * towards * towards * towards));
}

void applyVolumetricLighting(
  uint2 pixelCoordinate,
  inout RNG randomState,
  CameraDirections primaryRayDirections,
  bool pixelIsActive,
  bool primaryMiss,
  float viewDistance,
  float radianceScale,
  float volumetricRadianceScale,
  vec3 remodulatedTotalSecondaryRadiance,
  vec3 sharedRadiance,
  out vec3 volumetricPreintegratedRadiance,
  out vec3 volumeAttenuation,
  out vec3 controlMaskVolumeAttenuation,
  out vec3 alphaBlendOutput,
  out float backgroundAlpha,
  out vec3 radianceOutput)
{
  // Override the default volume sampling RNG seed offset
  setVolumeSamplingRngSeed(1);

  // Calculate volumetric radiance and attenuation if volumetric lighting is enabled

  volumetricPreintegratedRadiance = vec3(0);
  volumeAttenuation = vec3(1);
  controlMaskVolumeAttenuation = vec3(1);
  alphaBlendOutput = vec3(0);
  backgroundAlpha = 1.0f;

  // Note: This is only evaluated when volumetrics are enabled, no external check is needed.
  // Todo: Using Primary linear view Z for now, not the best option as this does not work with PSR (among other effects like
  // Portals and particles), but fine for initial testing.
  // Skipped at union-inactive pixels: the integration is expensive and its result only contributes
  // through paths gated on remodulated radiance, which is zero at those pixels anyway.
  // When sparse volumetrics is disabled for this pixel's primary classification, volumetrics run at
  // every pixel (full rate) and are not scaled below.
  const bool fullRateVolumetrics = primaryMiss
    ? !bool(cb.sparseRenderingArgs.enableSparseVolumetricsPrimaryMiss)
    : !bool(cb.sparseRenderingArgs.enableSparseVolumetricsPrimaryHit);
  if (pixelIsActive || fullRateVolumetrics)
  {
    vec2 volumeUV = cameraPixelCoordinateToScreenUV(cb.camera, pixelCoordinate);
    volumeUV.x /= cb.volumeArgs.numFroxelVolumes;
    integrateVolumetricNEE(
      randomState, VolumeFilteredRadianceAge, VolumeFilteredRadianceY, VolumeFilteredRadianceCoCg,
      cb.volumeArgs, cb.timeSinceStartMS, pixelCoordinate, volumeUV, primaryMiss, cameraGetWorldPosition(cb.camera), viewDistance, primaryRayDirections.worldDirection,
      volumetricPreintegratedRadiance, volumeAttenuation);
    controlMaskVolumeAttenuation = volumeAttenuation;
  }
  else if (cb.enableDlssNrVolumetricControlMask)
  {
    // The control mask remains dense when volumetric radiance integration uses sparse pixels.
    RNG controlMaskRandomState = randomState;
    controlMaskVolumeAttenuation = integrateVolumetricTransmittance(
      controlMaskRandomState,
      cb.volumeArgs,
      cb.timeSinceStartMS,
      primaryMiss,
      cameraGetWorldPosition(cb.camera),
      viewDistance,
      primaryRayDirections.worldDirection);
  }

  // Session 14 (AquaMark3): sky and backdrop only get part of the volumetric fog, so the mountain range stays visible
  if (primaryMiss)
  {
    volumetricPreintegratedRadiance *= cb.volumeArgs.skyFogAmount;
    volumeAttenuation = lerp(vec3(1.0f), volumeAttenuation, cb.volumeArgs.skyFogAmount);
  }

  applySmoke(randomState, cameraGetWorldPosition(cb.camera), primaryRayDirections.worldDirection, primaryMiss ? 10000.0f : viewDistance,
             volumetricPreintegratedRadiance, volumeAttenuation);

  applyMist(cameraGetWorldPosition(cb.camera), primaryRayDirections.worldDirection, primaryMiss ? cb.volumeArgs.mistSkyDistance : viewDistance,
            volumetricPreintegratedRadiance, volumeAttenuation);

  applyBeams(randomState, cameraGetWorldPosition(cb.camera), primaryRayDirections.worldDirection, primaryMiss ? 10000.0f : viewDistance,
             volumetricPreintegratedRadiance);

  applyBubbles(cameraGetWorldPosition(cb.camera), primaryRayDirections.worldDirection, primaryMiss ? 10000.0f : viewDistance,
               volumetricPreintegratedRadiance, volumeAttenuation);

  // Stochastic alpha blend

  if (cb.enableStochasticAlphaBlend)
  {    
    AlphaBlendSurface surface = AlphaBlendSurface.createFromPacked(AlphaBlendGBuffer[pixelCoordinate], cb.alphaBlendSurfacePackMult);
    vec3 cameraPosition = cameraGetWorldPosition(cb.camera);
    vec4 centerLight = AlphaBlendRadiance[pixelCoordinate];
    bool discardPixel = cb.stochasticAlphaBlendDiscardBlackPixel && all(centerLight.xyz == 0);

    if (!discardPixel && surface.isValid())
    {
      vec3 particleNormal = surface.normal;
      backgroundAlpha = surface.backgroundTransparency;

      vec4 totalLight = vec4(centerLight.xyz, 1);

      if (cb.stochasticAlphaBlendEnableFilter)
      {
        float minHitT = surface.hitT;
        float maxHitT = surface.hitT;
        float4 multilayerLight = totalLight;
        for (int i = 0; i < 25; ++i)
        {
          int2 offset = int2(i % 5, i / 5) - 2;
          if (all(offset == 0))
          {
            continue;
          }
          int2 neighborPixel = clamp(int2(pixelCoordinate) + offset * 2, int2(0), cb.camera.resolution - 1);

          AlphaBlendSurface neighborSurface = AlphaBlendSurface.createFromPacked(AlphaBlendGBuffer[neighborPixel], cb.alphaBlendSurfacePackMult);
          if (neighborSurface.isValid())
          {
            const CameraDirections neighborRayDirections = cameraPixelCoordinateToDirection(cb.camera, neighborPixel.xy);
            vec3 neighborPosition = cameraPosition + neighborSurface.hitT * neighborRayDirections.worldDirection;

            const float transparencyBandwidth = 0.05;
            const float distanceWeight = 0.5;
            float weight = exp(
              -abs(neighborSurface.backgroundTransparency - surface.backgroundTransparency) / transparencyBandwidth +
              // Note: Convert offset to float to avoid need for integer dot product Vulkan feature to be enabled.
              -distanceWeight * dot(float2(offset), float2(offset))
            );

            minHitT = min(minHitT, neighborSurface.hitT);
            maxHitT = max(maxHitT, neighborSurface.hitT);

            vec4 neighborLight = AlphaBlendRadiance[neighborPixel];
            multilayerLight += vec4(neighborLight.xyz * weight, weight);
          }
        }
        multilayerLight.rgb /= multilayerLight.w;

        float depthRange = maxHitT - minHitT;
        float depthBandwidth = 0.05;
        totalLight.xyz = lerp(totalLight.xyz, multilayerLight.xyz, saturate(depthRange / surface.hitT / depthBandwidth));
      }
      alphaBlendOutput = totalLight.xyz;

      if (cb.volumeArgs.enable)
      {
        float alphaBlendSurfaceLinearViewZ = surface.hitT * primaryRayDirections.viewDirection.z;

        vec2 volumeUV = cameraPixelCoordinateToScreenUV(cb.camera, pixelCoordinate);
        volumeUV.x /= cb.volumeArgs.numFroxelVolumes;
        
        vec3 alphaVolumetricPreintegratedRadiance = vec3(0.0f, 0.0f, 0.0f);
        vec3 alphaVolumetricAttenuation = vec3(1.0f, 1.0f, 1.0f);
        integrateVolumetricNEE(
          randomState, VolumeFilteredRadianceAge, VolumeFilteredRadianceY, VolumeFilteredRadianceCoCg,
          cb.volumeArgs, cb.timeSinceStartMS, pixelCoordinate, volumeUV, false, cameraGetWorldPosition(cb.camera), surface.hitT, primaryRayDirections.worldDirection,
          alphaVolumetricPreintegratedRadiance, alphaVolumetricAttenuation);
        applyMist(cameraGetWorldPosition(cb.camera), primaryRayDirections.worldDirection, surface.hitT, alphaVolumetricPreintegratedRadiance, alphaVolumetricAttenuation);

        alphaBlendOutput *= alphaVolumetricAttenuation * (1 - backgroundAlpha);
        alphaBlendOutput += alphaVolumetricPreintegratedRadiance * (1 - backgroundAlpha);
      }
      else
      {
        const vec4 fogColor = calculateFog(surface.hitT);
        alphaBlendOutput = alphaBlendOutput * (1.0f - fogColor.a) + fogColor.rgb * fogColor.a;
        alphaBlendOutput *= (1 - backgroundAlpha);
      }

      // No sparse compensation scaling: alphaBlendOutput is already a dense per-pixel signal.
      // composite_alpha_blend writes AlphaBlendRadiance at every pixel, sampling the denoised
      // (dense) primary radiance buffers, so there are no sparse holes to compensate for.
      // Applying radianceScale here would over-count active pixels and amplify surfaces seen
      // through alpha-blended particles.

      if (surface.hasEmissive)
      {
        alphaBlendOutput += sharedRadiance;
      }
    }

    updateAlphaBlendDebugView(pixelCoordinate, surface);
  }

  radianceOutput = volumetricPreintegratedRadiance * volumetricRadianceScale;
  radianceOutput += remodulatedTotalSecondaryRadiance * volumeAttenuation;
}

void applySkyContribution(
  uint2 pixelCoordinate,
  CameraDirections primaryRayDirections,
  bool primaryMiss,
  float radianceScale,
  vec3 volumeAttenuation,
  inout vec3 radianceOutput)
{
  if (!primaryMiss)
  {
    return;
  }

  vec3 skyContribution;
  if (cb.domeLightArgs.active)
  {
    skyContribution = cb.domeLightArgs.radiance * sampleDomeLightTexture(SkyLight, primaryRayDirections.worldDirection, cb.domeLightArgs.worldToLightTransform) * volumeAttenuation;
  }
  else
  {
    vec2 screenUV = cameraPixelCoordinateToScreenUV(cb.camera, pixelCoordinate);
    skyContribution = cb.skyBrightness * SkyLight.SampleLevel(screenUV, 0) * volumeAttenuation;
  }

  if (cb.sparseRenderingArgs.mode != SparseRenderingMode::Off &&
      cb.sparseRenderingArgs.enableSparsePrimaryRayMissComposition)
  {
    skyContribution *= radianceScale;
  }

  radianceOutput += skyContribution;
}

float applyFog(
  float viewDistance,
  float radianceScale,
  inout vec3 radianceOutput)
{
  if (cb.volumeArgs.enable)
  {
    return 1.0f; // Volumetric fog is applied in volume integration
  }

  // Todo: Using view distance is a bit of a hack here, the primary emissive contribution will not be fully weighted correctly
  // as emissive hits will be over-attenuated.
  vec4 fogColor = calculateFog(viewDistance);

  if (cb.sparseRenderingArgs.mode != SparseRenderingMode::Off)
  {
    fogColor.xyz *= radianceScale;
  }

  // Blend fog over output
  radianceOutput = lerp(radianceOutput, fogColor.rgb, fogColor.a);

  return 1.0f - fogColor.a;
}

vec4 compositeResult(
  uint2 pixelCoordinate,
  bool pixelIsActive,
  GeometryFlags geometryFlags,
  float primaryLinearViewZ,
  bool primaryMiss,
  out float controlMaskTransmittance)
{
  RNG randomState = createRNG(pixelCoordinate, cb.frameIdx, 0);

  // Load GBuffer Information.
  // PrimaryAttenuation and secondary GBuffer data are needed at every PSR pixel so the secondary
  // composition path in loadInputRadiance produces correct results regardless of sparse active
  // state. Primary GBuffer reads stay gated since
  // loadPrimaryRadiance is skipped on sparse-inactive pixels.
  const vec3 primaryAttenuation = r11g11b10ToColor(PrimaryAttenuation[pixelCoordinate]);
  vec3 primaryAlbedo = vec3(0);
  vec3 primarySpecularAlbedo = vec3(0);
  float perceptualRoughness = 0.0f;
  vec3 secondaryAttenuation = vec3(0);
  vec3 secondaryAlbedo = vec3(0);
  vec3 secondarySpecularAlbedo = vec3(0);
  if (geometryFlags.secondarySurfaceMask)
  {
    secondaryAttenuation = r11g11b10ToColor(imageLoad(SecondaryAttenuation, pixelCoordinate));
    secondaryAlbedo = SecondaryAlbedo[pixelCoordinate].xyz;
    secondarySpecularAlbedo = SecondarySpecularAlbedo[pixelCoordinate].xyz;
  }
  if (pixelIsActive)
  {
    primaryAlbedo = PrimaryAlbedo[pixelCoordinate].xyz;
    primarySpecularAlbedo = PrimarySpecularAlbedo[pixelCoordinate].xyz;
    perceptualRoughness = PrimaryVirtualWorldNormalPerceptualRoughness[pixelCoordinate].w;
  }

  // Reconstruct the primary ray direction and view hit distance for the current pixel

  const CameraDirections primaryRayDirections = cameraPixelCoordinateToDirection(cb.camera, pixelCoordinate);
  const vec3 viewPosition = cameraReconstructViewPosition(cb.camera, primaryRayDirections.viewDirection, primaryLinearViewZ);
  // Note: Should be equal to the virtual hit distance just without needing to read it (since we need the linear view Z in world space for
  // other calculations here anyways and can just use it to reconstruct this).
  const float viewDistance = length(viewPosition);

  vec3 sharedRadiance;
  vec3 remodulatedTotalPrimaryRadiance;
  vec3 remodulatedTotalSecondaryRadiance;

  vec3 volumetricPreintegratedRadiance;
  vec3 volumeAttenuation;
  vec3 controlMaskVolumeAttenuation;
  vec3 alphaBlendOutput;
  float backgroundAlpha;
  vec3 radianceOutput;
  vec3 sharedFinalOutput;

  // Determine radiance scales for sparse rendering. Scaling only applies at active pixels;
  // at inactive pixels the contributions that would be scaled (alpha blend, fog, sky) come from
  // dense buffers and should not be amplified.
  //   Note: if we reach this point for a primary ray miss when sparse primary ray misses are disabled
  //   then do not scale up the result (i.e. keep radianceScale = 1).
  const bool sparseScalingActive = pixelIsActive &&
                                   cb.sparseRenderingArgs.mode != SparseRenderingMode::Off &&
                                   (!primaryMiss || cb.sparseRenderingArgs.enableSparsePrimaryRayMissComposition);

  float radianceScale = 1.f;
  // Volumetric in-scatter is integrated at any active pixel (independent of primaryMiss / sky
  // sparse-composition), so its compensation scale must be computed independently of sparseScalingActive.
  // When sparse volumetrics is disabled for this pixel's primary classification, volumetrics run at every pixel and need no compensation.
  float volumetricRadianceScale = 1.f;
  if (sparseScalingActive)
  {
    // Sky, fog, and volumetrics compensate for inactive samples at the current sampling rate.
    radianceScale = calculateRadianceScaleFromSamplingRate(SparseRenderingPixelSamplingRate[pixelCoordinate]);
  }
  const bool sparseVolumetricsForThisPixel = primaryMiss
    ? bool(cb.sparseRenderingArgs.enableSparseVolumetricsPrimaryMiss)
    : bool(cb.sparseRenderingArgs.enableSparseVolumetricsPrimaryHit);
  if (pixelIsActive &&
      cb.sparseRenderingArgs.mode != SparseRenderingMode::Off &&
      sparseVolumetricsForThisPixel)
  {
    volumetricRadianceScale = calculateRadianceScaleFromSamplingRate(SparseRenderingPixelSamplingRate[pixelCoordinate]);
  }

  // Load Input Radiance
  loadInputRadiance(
    pixelCoordinate, geometryFlags, pixelIsActive,
    primaryAlbedo, primarySpecularAlbedo, primaryAttenuation,
    secondaryAlbedo, secondarySpecularAlbedo, secondaryAttenuation,
    perceptualRoughness, primaryMiss,
    sharedRadiance,
    remodulatedTotalPrimaryRadiance, remodulatedTotalSecondaryRadiance);

  // Calculate volumetric lighting
  applyVolumetricLighting(
    pixelCoordinate, randomState, primaryRayDirections, pixelIsActive, primaryMiss, viewDistance,
    radianceScale, volumetricRadianceScale, remodulatedTotalSecondaryRadiance, sharedRadiance,
    volumetricPreintegratedRadiance, volumeAttenuation, controlMaskVolumeAttenuation,
    alphaBlendOutput, backgroundAlpha, radianceOutput);

  // Calculate final combined radiance output
  // Note: The primary hit accumulated radiance value is not affected by the throughput (rather takes attenuation into account
  // while accumulating already), so it can be added in here without issue.
  radianceOutput += remodulatedTotalPrimaryRadiance * volumeAttenuation;

  // Note: Shared radiance should always be pre-attenuated so no need to factor that in here - it contains multiple layers of signal so each contribution must be attenuated inline.
  radianceOutput += sharedRadiance;

  // Add sky radiance
  applySkyContribution(pixelCoordinate, primaryRayDirections, primaryMiss, radianceScale, volumeAttenuation, radianceOutput);

  // Apply fog
  const float fogTransmittance = applyFog(viewDistance, radianceScale, radianceOutput);
  controlMaskTransmittance = calcBt709Luminance(saturate(controlMaskVolumeAttenuation));
  controlMaskTransmittance *= fogTransmittance * backgroundAlpha;

  // Combine the alpha-blended foreground with the background before upscaling.
  return vec4(radianceOutput * backgroundAlpha + alphaBlendOutput, 1.f);
}

[shader("compute")]
[numthreads(COMPOSITE_THREAD_GROUP_WIDTH, COMPOSITE_THREAD_GROUP_HEIGHT, 1)]
void main(uint2 threadIndex : SV_DispatchThreadID, uint2 localIndex : SV_GroupThreadID)
{
  if (any(threadIndex >= cb.camera.resolution))
  {
    return;
  }

  preCompositeDebugView(threadIndex);

  uvec2 pixelCoordinate;
  const bool pixelIsActive = loadPixelCoordinate(
    threadIndex, ActiveLocalPixelCoords,
    cb.camera.resolution, cb.sparseRenderingArgs, pixelCoordinate);

  // Load GBuffer Information.
  // Always loaded (even at inactive pixels) because compositeResult uses primaryLinearViewZ
  // to compute viewDistance for fog and the alpha-blend volumetric path, and consults geometryFlags
  // for secondarySurfaceMask / firstSampledLobeIsSpecular.
  const GeometryFlags geometryFlags = geometryFlagsReadFromGBuffer(pixelCoordinate, SharedFlags);
  const float primaryLinearViewZ = PrimaryLinearViewZ[pixelCoordinate];
  // Note: Relying on the same sentinel value outputted to the linear view Z which NRD relies on, so this is safe (and lets us not have to read
  // in the cone radius texture which typically contains the flag we use to determine this).
  const bool primaryMiss = primaryLinearViewZ == cb.primaryDirectMissLinearViewZ
                           && !geometryFlags.performedAnyPSR();  // must not be PSR

  // Written from composite (rather than the prepare RR pass) so the value is gated by sparse activity
  if (cb.writeRayReconstructionHitDistance)
  {
    float hitDistance = 0;
    if (pixelIsActive && !primaryMiss &&
        (cb.enableReSTIRGI || geometryFlags.firstSampledLobeIsSpecular))
    {
      hitDistance = PrimaryIndirectSpecularRadianceHitDistance[pixelCoordinate].a;
    }
    RayReconstructionHitDistanceOutput[pixelCoordinate] = hitDistance;
  }

  float controlMaskTransmittance;
  vec4 finalOutput = compositeResult(
    pixelCoordinate, pixelIsActive, geometryFlags, primaryLinearViewZ, primaryMiss,
    controlMaskTransmittance);

  if (cb.enableDlssNrVolumetricControlMask)
  {
    // Fog and alpha-blended volumetrics carry no stable surface detail for DLSS-NR to enhance.
    // Transmittance preserves the surface controls in clear regions and suppresses them as fog becomes opaque.
    const vec4 surfaceControlMask = DlssNrControlMask[pixelCoordinate];
    DlssNrControlMask[pixelCoordinate] = vec4(surfaceControlMask.rgb * controlMaskTransmittance, 1.f);
  }

  FinalOutput[pixelCoordinate] = accumulate(pixelCoordinate, finalOutput, cb.accumulationArgs, true, AccumulatedFinalOutput);

  // Note: we only debug output for active pixels
  postCompositeDebugView(pixelCoordinate, geometryFlags, pixelIsActive);
}
