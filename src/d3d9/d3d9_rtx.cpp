#pragma once

#include <fstream>
#include "d3d9_include.h"
#include "d3d9_state.h"

#include "d3d9_util.h"
#include "d3d9_buffer.h"

#include "d3d9_rtx.h"
#include "d3d9_device.h"

#include "../util/util_fastops.h"
#include "../util/util_math.h"
#include "d3d9_rtx_utils.h"
#include "d3d9_texture.h"
#include "../dxvk/rtx_render/rtx_terrain_baker.h"

#include <cassert>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include "../dxvk/rtx_render/rtx_flow.h"
#include <cstring>
#include <unordered_map>
#include <sstream>
#include <unordered_set>
#include <set>

namespace dxvk {

  // Session 14: does the bound vertex shader match one of the comma-separated name prefixes?
  static bool matchesShaderPrefix(const D3D9CommonShader* shader, const std::string& names) {
    if (shader == nullptr || names.empty()) {
      return false;
    }
    const std::string vsName = shader->GetName();
    std::stringstream ss(names);
    std::string token;
    while (std::getline(ss, token, ',')) {
      if (!token.empty() && vsName.compare(0, token.size(), token) == 0) {
        return true;
      }
    }
    return false;
  }

  static const bool s_isDxvkResolutionEnvVarSet = (env::getEnvVar("DXVK_RESOLUTION_WIDTH") != "") || (env::getEnvVar("DXVK_RESOLUTION_HEIGHT") != "");
  
  // We only look at RT 0 currently.
  const uint32_t kRenderTargetIndex = 0;

  #define CATEGORIES_REQUIRE_DRAW_CALL_STATE  InstanceCategories::Sky, InstanceCategories::Terrain
  #define CATEGORIES_REQUIRE_GEOMETRY_COPY    InstanceCategories::Terrain, InstanceCategories::WorldUI

  D3D9Rtx::D3D9Rtx(D3D9DeviceEx* d3d9Device, bool enableDrawCallConversion)
    : m_rtStagingData(d3d9Device->GetDXVKDevice(), "RtxStagingDataAlloc: D3D9", (VkMemoryPropertyFlagBits) (VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
    , m_parent(d3d9Device)
    , m_enableDrawCallConversion(enableDrawCallConversion)
    , m_pGeometryWorkers(enableDrawCallConversion ? std::make_unique<GeometryProcessor>(numGeometryProcessingThreads(), "geometry-processing") : nullptr) {
  }

  void D3D9Rtx::SkinningMatrixPool::clear() {
    m_blockIndex = 0;
    m_nextIndexInBlock = 0;
  }

  const Matrix4* D3D9Rtx::SkinningMatrixPool::stageBones(const Matrix4* source, size_t matrixCount) {
    assert(matrixCount <= kMatricesPerBlock);
    if (matrixCount == 0) {
      return nullptr;
    }
    for (;;) {
      if (m_blocks.empty()) {
        m_blocks.push_back(std::make_unique<Block>());
        m_blockIndex = 0;
        m_nextIndexInBlock = 0;
      } else if (m_nextIndexInBlock + matrixCount > kMatricesPerBlock) {
        ++m_blockIndex;
        m_nextIndexInBlock = 0;
        if (m_blockIndex == m_blocks.size()) {
          m_blocks.push_back(std::make_unique<Block>());
        }
        continue;
      }
      break;
    }
    Matrix4* const dest = m_blocks[m_blockIndex]->m_matrices.data() + m_nextIndexInBlock;
    memcpy(dest, source, matrixCount * sizeof(Matrix4));
    m_nextIndexInBlock += matrixCount;
    return dest;
  }

  void D3D9Rtx::Initialize() {
    m_vsVertexCaptureData = m_parent->CreateConstantBuffer(false,
                                        sizeof(D3D9RtxVertexCaptureData),
                                        DxsoProgramType::VertexShader,
                                        DxsoConstantBuffers::VSVertexCaptureData);

    // Get constant buffer bindings from D3D9
    m_parent->EmitCs([vertexCaptureCB = m_vsVertexCaptureData](DxvkContext* ctx) {
      const uint32_t vsFixedFunctionConstants = computeResourceSlotId(DxsoProgramType::VertexShader, DxsoBindingType::ConstantBuffer, DxsoConstantBuffers::VSFixedFunction);
      const uint32_t psSharedStateConstants = computeResourceSlotId(DxsoProgramType::PixelShader, DxsoBindingType::ConstantBuffer, DxsoConstantBuffers::PSShared);
      static_cast<RtxContext*>(ctx)->setConstantBuffers(vsFixedFunctionConstants, psSharedStateConstants, vertexCaptureCB);
    });
  }

  const Direct3DState9& D3D9Rtx::d3d9State() const {
    return *m_parent->GetRawState();
  }

  template<typename T>
  void D3D9Rtx::copyIndices(const uint32_t indexCount, T*& pIndicesDst, T* pIndices, uint32_t& minIndex, uint32_t& maxIndex) {
    ScopedCpuProfileZone();

    assert(indexCount >= 3);

    // Find min/max index
    {
      ScopedCpuProfileZoneN("Find min/max");

      fast::findMinMax<T>(indexCount, pIndices, minIndex, maxIndex);
    }

    // Modify the indices if the min index is non-zero
    {
      ScopedCpuProfileZoneN("Copy indices");

      if (minIndex != 0) {
        fast::copySubtract<T>(pIndicesDst, pIndices, indexCount, (T) minIndex);
      } else {
        memcpy(pIndicesDst, pIndices, sizeof(T) * indexCount);
      }
    }
  }

  template<typename T>
  DxvkBufferSlice D3D9Rtx::processIndexBuffer(const uint32_t indexCount, const uint32_t startIndex, const IndexContext& indexCtx, uint32_t& minIndex, uint32_t& maxIndex) {
    ScopedCpuProfileZone();

    const uint32_t indexStride = sizeof(T);
    const size_t numIndexBytes = indexCount * indexStride;
    const size_t indexOffset = indexStride * startIndex;

    auto processing = [this, &indexCtx, indexCount](const size_t offset, const size_t size) -> D3D9CommonBuffer::RemixIndexBufferMemoizationData {
      D3D9CommonBuffer::RemixIndexBufferMemoizationData result;

      // Get our slice of the staging ring buffer
      result.slice = m_rtStagingData.alloc(CACHE_LINE_SIZE, size);

      // Acquire prevents the staging allocator from re-using this memory
      result.slice.buffer()->acquire(DxvkAccess::Read);

      const uint8_t* pBaseIndex = (uint8_t*) indexCtx.indexBuffer.mapPtr + offset;

      T* pIndices = (T*) pBaseIndex;
      T* pIndicesDst = (T*) result.slice.mapPtr(0);
      copyIndices<T>(indexCount, pIndicesDst, pIndices, result.min, result.max);

      return result;
    };

    if (enableIndexBufferMemoization() && indexCtx.ibo != nullptr) {
      // If we have an index buffer, we can utilize memoization
      D3D9CommonBuffer::RemixIboMemoizer& memoization = indexCtx.ibo->remixMemoization;
      const auto result = memoization.memoize(indexOffset, numIndexBytes, processing);
      minIndex = result.min;
      maxIndex = result.max;
      return result.slice;
    }

    // No index buffer (so no memoization) - this could be a DrawPrimitiveUP call (where IB data is passed inline)
    const auto result = processing(indexOffset, numIndexBytes);
    minIndex = result.min;
    maxIndex = result.max;
    return result.slice;
  }

  DxvkBufferSlice allocVertexCaptureBuffer(DxvkDevice* pDevice, const VkDeviceSize size) {
    DxvkBufferCreateInfo info;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    info.access = VK_ACCESS_TRANSFER_READ_BIT;
    info.stages = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    info.size = size;
    return DxvkBufferSlice(pDevice->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::AppBuffer, "Vertex Capture Buffer"));
  }

  void D3D9Rtx::prepareVertexCapture(const int vertexIndexOffset) {
    ScopedCpuProfileZone();

    static_assert(sizeof CapturedVertex == 48, "The injected shader code is expecting this exact structure size to work correctly, see emitVertexCaptureWrite in dxso_compiler.cpp");

    auto BoundShaderHas = [&](const D3D9CommonShader* shader, DxsoUsage usage, bool inOut)-> bool {
      if (shader == nullptr)
        return false;

      const auto& sgn = inOut ? shader->GetIsgn() : shader->GetOsgn();
      for (uint32_t i = 0; i < sgn.elemCount; i++) {
        const auto& decl = sgn.elems[i];
        if (decl.semantic.usageIndex == 0 && decl.semantic.usage == usage)
          return true;
      }
      return false;
    };

    // Get common shaders to query what data we can capture
    const D3D9CommonShader* vertexShader = d3d9State().vertexShader.ptr() != nullptr ? d3d9State().vertexShader->GetCommonShader() : nullptr;

    RasterGeometry& geoData = m_activeDrawCallState.geometryData;

    // Known stride for vertex capture buffers
    const uint32_t stride = sizeof(CapturedVertex);
    const size_t vertexCaptureDataSize = align(geoData.vertexCount * stride, CACHE_LINE_SIZE);

    DxvkBufferSlice slice = allocVertexCaptureBuffer(m_parent->GetDXVKDevice().ptr(), vertexCaptureDataSize);

    geoData.positionBuffer = RasterBuffer(slice, 0, stride, VK_FORMAT_R32G32B32A32_SFLOAT);
    assert(geoData.positionBuffer.offset() % 4 == 0);

    // Per-shader opt-in to VS-output texcoords (rtx.vertexCapturedTexcoordShaderNames). AquaMark3's
    // terrain shader samples its albedo with planar world-position UVs computed into oT0, while its
    // input TEXCOORD0 is a patch-wide 0..1 mapping; other shaders need the input UVs instead.
    bool shaderWantsCapturedTexcoords = false;
    if (d3d9State().vertexShader.ptr() != nullptr) {
      static const std::vector<std::string> capturedTexcoordShaderPrefixes = []() {
        std::vector<std::string> prefixes;
        std::stringstream ss(vertexCapturedTexcoordShaderNames());
        std::string token;
        while (std::getline(ss, token, ',')) {
          if (!token.empty()) {
            prefixes.push_back(token);
          }
        }
        return prefixes;
      }();
      if (!capturedTexcoordShaderPrefixes.empty()) {
        const std::string vsName = d3d9State().vertexShader->GetCommonShader()->GetName();
        for (const auto& prefix : capturedTexcoordShaderPrefixes) {
          if (vsName.compare(0, prefix.size(), prefix) == 0) {
            shaderWantsCapturedTexcoords = true;
            break;
          }
        }
      }
    }

    if (BoundShaderHas(vertexShader, DxsoUsage::Texcoord, false)
        && (useVertexCapturedTexcoords() || shaderWantsCapturedTexcoords || !geoData.texcoordBuffer.defined() || !RtxGeometryUtils::isTexcoordFormatValid(geoData.texcoordBuffer.vertexFormat()))) {
      // By default we only capture VS output texcoords when the input vertex declaration didn't
      // already provide them.  Overriding valid input texcoords with the VS output is opt-in
      // (useVertexCapturedTexcoords), since the data a VS writes to the :TEXCOORD attribute isn't
      // always actual UVs and its memory layout can't be assumed for all games.
      const uint32_t texcoordOffset = offsetof(CapturedVertex, texcoord0);
      geoData.texcoordBuffer = RasterBuffer(slice, texcoordOffset, stride, VK_FORMAT_R32G32_SFLOAT);
      assert(geoData.texcoordBuffer.offset() % 4 == 0);
    }

    // Check if we should/can get normals.  We don't see a lot of games sending normals to pixel shader, so we must capture from the IA output (or Vertex input)
    if ((BoundShaderHas(vertexShader, DxsoUsage::Normal, false) || BoundShaderHas(vertexShader, DxsoUsage::Normal, true)) && useVertexCapturedNormals()) {
      const uint32_t normalOffset = offsetof(CapturedVertex, normal0);
      geoData.normalBuffer = RasterBuffer(slice, normalOffset, stride, VK_FORMAT_R32G32B32_SFLOAT);
      assert(geoData.normalBuffer.offset() % 4 == 0);
    } else {
      geoData.normalBuffer = RasterBuffer();
    }

    // Check if we should/can get colors
    if (BoundShaderHas(vertexShader, DxsoUsage::Color, false) &&
        (d3d9State().pixelShader.ptr() == nullptr || matchesShaderPrefix(d3d9State().vertexShader->GetCommonShader(), fadeAlphaShaderNames()))) {
      const uint32_t colorOffset = offsetof(CapturedVertex, color0);
      geoData.color0Buffer = RasterBuffer(slice, colorOffset, stride, VK_FORMAT_B8G8R8A8_UNORM);
      assert(geoData.color0Buffer.offset() % 4 == 0);
    }

    auto constants = m_vsVertexCaptureData->allocSlice();

    // Upload
    auto& data = *reinterpret_cast<D3D9RtxVertexCaptureData*>(constants.mapPtr);
    data.invProj = inverse(m_activeDrawCallState.transformData.viewToProjection);
    if (m_spritePullScale != 1.0f) {
      // Scale view-space xyz about the eye: nearer, but unchanged on screen.
      const float s = m_spritePullScale;
      data.invProj = Matrix4(Vector4(s, 0.f, 0.f, 0.f), Vector4(0.f, s, 0.f, 0.f), Vector4(0.f, 0.f, s, 0.f), Vector4(0.f, 0.f, 0.f, 1.f)) * data.invProj;
    }
    data.viewToWorld = inverseAffine(m_activeDrawCallState.transformData.worldToView);
    data.worldToObject = inverseAffine(m_activeDrawCallState.transformData.objectToWorld);
    data.normalTransform = m_activeDrawCallState.transformData.objectToWorld;
    data.baseVertex = (uint32_t)std::max(0, vertexIndexOffset);

    m_parent->EmitCs([cVertexDataSlice = slice,
                      cConstantBuffer = m_vsVertexCaptureData,
                      cConstants = constants](DxvkContext* ctx) {
      // Bind the new constants to buffer
      ctx->invalidateBuffer(cConstantBuffer, cConstants);

      // Invalidate rest of the members
      // customWorldToProjection is not invalidated as its use is controlled by D3D9SpecConstantId::CustomVertexTransformEnabled being enabled
      ctx->bindResourceBuffer(getVertexCaptureBufferSlot(), cVertexDataSlice);
    });
  }

  // Session 14 (AquaMark3): fixed terrain (rtx.staticTerrainShaderName, rtx.staticTerrainHeightFile)
  namespace {
    struct StaticTerrainMesh {
      bool tried = false;
      bool ok = false;
      float extent = 0.f;
      DxvkBufferSlice vertices;   // position xyz, normal xyz, uv, colour B8G8R8A8
      DxvkBufferSlice indices;
      uint32_t vertexCount = 0;
      uint32_t indexCount = 0;
      bool hashed = false;
      GeometryHashes hashes;
      float zMin = 0.f, zMax = 0.f;   // staticTerrainBox
      VkFrontFace frontFace = VK_FRONT_FACE_CLOCKWISE;
    };
    StaticTerrainMesh sStaticTerrain;
    constexpr uint32_t kStaticTerrainStride = 36;

    bool buildStaticTerrainMesh(DxvkDevice* device, const std::string& path, float uvScale, bool gameWindingUp) {
      StaticTerrainMesh& t = sStaticTerrain;
      std::ifstream f(path, std::ios::binary);
      uint32_t n = 0;
      float spacing = 0.f;
      f.read(reinterpret_cast<char*>(&n), 4);
      f.read(reinterpret_cast<char*>(&spacing), 4);
      if (!f || n < 2 || n > 4097 || !(spacing > 0.f)) {
        Logger::warn(str::format("[RTX-StaticTerrain] cannot read ", path));
        return false;
      }
      std::vector<float> h(size_t(n) * n);
      f.read(reinterpret_cast<char*>(h.data()), h.size() * sizeof(float));
      if (!f) {
        Logger::warn(str::format("[RTX-StaticTerrain] height file too short: ", path));
        return false;
      }
      const uint32_t vertexCount = n * n;
      const uint32_t indexCount = (n - 1) * (n - 1) * 6;
      DxvkBufferCreateInfo info;
      info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
      info.access = VK_ACCESS_TRANSFER_READ_BIT;
      info.stages = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
      // host-cached: Remix reads the mesh on the CPU (hash once); uncached reads were very slow
      const VkMemoryPropertyFlags memory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
      info.size = VkDeviceSize(vertexCount) * kStaticTerrainStride;
      Rc<DxvkBuffer> vb = device->createBuffer(info, memory, DxvkMemoryStats::Category::AppBuffer, "AM3 static terrain vertices");
      info.size = VkDeviceSize(indexCount) * sizeof(uint32_t);
      Rc<DxvkBuffer> ib = device->createBuffer(info, memory, DxvkMemoryStats::Category::AppBuffer, "AM3 static terrain indices");
      uint8_t* v = reinterpret_cast<uint8_t*>(vb->mapPtr(0));
      uint32_t* idx = reinterpret_cast<uint32_t*>(ib->mapPtr(0));
      if (v == nullptr || idx == nullptr) {
        Logger::warn("[RTX-StaticTerrain] buffers not host visible");
        return false;
      }
      auto H = [&](int32_t x, int32_t y) {
        x = std::clamp<int32_t>(x, 0, int32_t(n) - 1);
        y = std::clamp<int32_t>(y, 0, int32_t(n) - 1);
        return h[size_t(y) * n + x];
      };
      for (int32_t y = 0; y < int32_t(n); y++) {
        for (int32_t x = 0; x < int32_t(n); x++) {
          float* p = reinterpret_cast<float*>(v + (size_t(y) * n + x) * kStaticTerrainStride);
          p[0] = float(x) * spacing;
          p[1] = float(y) * spacing;
          p[2] = H(x, y);
          const float gx = (H(x + 1, y) - H(x - 1, y)) / (2.f * spacing);
          const float gy = (H(x, y + 1) - H(x, y - 1)) / (2.f * spacing);
          const float len = std::sqrt(gx * gx + gy * gy + 1.f);
          p[3] = -gx / len;
          p[4] = -gy / len;
          p[5] = 1.f / len;
          p[6] = p[0] * uvScale;
          p[7] = p[1] * uvScale;
          *reinterpret_cast<uint32_t*>(p + 8) = 0xFFFFFFFFu;
        }
      }
      uint32_t k = 0;
      for (uint32_t y = 0; y + 1 < n; y++) {
        for (uint32_t x = 0; x + 1 < n; x++) {
          const uint32_t a = y * n + x, b = a + 1, c = a + n, d = c + 1;
          // (a, b, d) turns counter-clockwise seen from above; match the game's winding
          if (gameWindingUp) {
            idx[k++] = a; idx[k++] = b; idx[k++] = d;
            idx[k++] = a; idx[k++] = d; idx[k++] = c;
          } else {
            idx[k++] = a; idx[k++] = d; idx[k++] = b;
            idx[k++] = a; idx[k++] = c; idx[k++] = d;
          }
        }
      }
      t.vertices = DxvkBufferSlice(vb);
      t.indices = DxvkBufferSlice(ib);
      t.vertexCount = vertexCount;
      t.indexCount = indexCount;
      t.extent = float(n - 1) * spacing;
      t.zMin = *std::min_element(h.begin(), h.end());
      t.zMax = *std::max_element(h.begin(), h.end());
      Logger::info(str::format("[RTX-StaticTerrain] built ", n, "x", n, " vertices, spacing ", spacing, ", extent ", t.extent, ", uv scale ", uvScale, ", game winding up ", gameWindingUp ? 1 : 0));
      return true;
    }
  }

  bool D3D9Rtx::filterStaticTerrain(const VertexContext vertexContext[caps::MaxStreams], int vertexIndexOffset, RasterGeometry& geoData) {
    m_staticTerrainPending = false;
    const std::string& name = staticTerrainShaderName();
    if (name.empty() || !m_parent->UseProgrammableVS() || d3d9State().vertexShader.ptr() == nullptr) {
      return false;
    }
    if (d3d9State().vertexShader->GetCommonShader()->GetName().compare(0, name.size(), name) != 0) {
      return false;
    }
    const VertexContext& vc = vertexContext[0];
    if (geoData.topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST || !geoData.indexBuffer.defined() || geoData.indexCount < 3 ||
        vc.mappedSlice.mapPtr == nullptr || vc.stride < 12) {
      return false;
    }
    const uint8_t* base = reinterpret_cast<const uint8_t*>(vc.mappedSlice.mapPtr) + vc.offset + int64_t(vc.stride) * vertexIndexOffset;
    const uint32_t indexStride = geoData.indexBuffer.stride();
    const uint8_t* src = reinterpret_cast<const uint8_t*>(geoData.indexBuffer.mapPtr(0));
    if (src == nullptr || (indexStride != 2 && indexStride != 4)) {
      return false;
    }
    auto index = [&](uint32_t i) -> uint32_t {
      return indexStride == 2 ? uint32_t(reinterpret_cast<const uint16_t*>(src)[i]) : reinterpret_cast<const uint32_t*>(src)[i];
    };
    auto pos = [&](uint32_t v) { return reinterpret_cast<const float*>(base + size_t(vc.stride) * v); };
    StaticTerrainMesh& t = sStaticTerrain;
    if (!t.tried) {
      t.tried = true;
      // winding of the game's terrain: sign of the largest triangle's normal z
      float best = 0.f;
      bool up = true;
      for (uint32_t i = 0; i + 2 < geoData.indexCount && i < 3000; i += 3) {
        const float* p0 = pos(index(i));
        const float* p1 = pos(index(i + 1));
        const float* p2 = pos(index(i + 2));
        const float cz = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
        if (std::abs(cz) > best) {
          best = std::abs(cz);
          up = cz > 0.f;
        }
      }
      t.frontFace = geoData.frontFace;
      t.ok = buildStaticTerrainMesh(m_parent->GetDXVKDevice().ptr(), staticTerrainHeightFile(), d3d9State().vsConsts.fConsts[19].z, up);
    }
    if (!t.ok) {
      return false;
    }
    // Keep only the game's triangles that are not completely inside the height map
    const float lim = t.extent;
    auto inside = [&](uint32_t v) {
      const float* p = pos(v);
      return p[0] >= 0.f && p[0] <= lim && p[1] >= 0.f && p[1] <= lim;
    };
    DxvkBufferSlice out = m_rtStagingData.alloc(CACHE_LINE_SIZE, size_t(geoData.indexCount) * indexStride);
    out.buffer()->acquire(DxvkAccess::Read);
    uint8_t* dst = reinterpret_cast<uint8_t*>(out.mapPtr(0));
    uint32_t kept = 0;
    for (uint32_t i = 0; i + 2 < geoData.indexCount; i += 3) {
      const uint32_t a = index(i), b = index(i + 1), c = index(i + 2);
      if (inside(a) && inside(b) && inside(c)) {
        continue;
      }
      std::memcpy(dst + size_t(kept) * indexStride, src + size_t(i) * indexStride, size_t(3) * indexStride);
      kept += 3;
    }
    if (kept == 0) {
      std::memcpy(dst, src, size_t(3) * indexStride);   // one triangle, so the draw stays valid
      kept = 3;
    }
    static uint32_t sLogged = 0;
    if (sLogged < 20 || (GetReflexFrameId() % 1000) == 0) {
      sLogged++;
      Logger::info(str::format("[RTX-StaticTerrain] f=", GetReflexFrameId(), " game triangles ", geoData.indexCount / 3, " kept outside the map ", kept / 3));
    }
    geoData.indexBuffer = RasterBuffer(out, 0, indexStride, geoData.indexBuffer.indexType());
    geoData.indexCount = kept;
    m_staticTerrainPending = true;
    return true;
  }

  void D3D9Rtx::submitStaticTerrain() {
    if (!m_staticTerrainPending) {
      return;
    }
    m_staticTerrainPending = false;
    StaticTerrainMesh& t = sStaticTerrain;
    RasterGeometry g;
    g.cullMode = VK_CULL_MODE_NONE;
    g.frontFace = t.frontFace;
    g.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    g.indexCount = t.indexCount;
    g.vertexCount = t.vertexCount;
    g.indexBuffer = RasterBuffer(t.indices, 0, 4, VK_INDEX_TYPE_UINT32);
    g.positionBuffer = RasterBuffer(t.vertices, 0, kStaticTerrainStride, VK_FORMAT_R32G32B32_SFLOAT);
    g.normalBuffer = RasterBuffer(t.vertices, 12, kStaticTerrainStride, VK_FORMAT_R32G32B32_SFLOAT);
    g.texcoordBuffer = RasterBuffer(t.vertices, 24, kStaticTerrainStride, VK_FORMAT_R32G32_SFLOAT);
    g.color0Buffer = RasterBuffer(t.vertices, 32, kStaticTerrainStride, VK_FORMAT_B8G8R8A8_UNORM);
    if (!t.hashed) {
      // hash once; the mesh never changes, so Remix builds its acceleration structure once
      t.hashes = computeHash(g, t.vertexCount - 1).get();
      t.hashes[HashComponents::VertexShader] = XXH3_64bits("am3-static-terrain", 18);
      t.hashes.precombine();
      t.hashed = true;
      Logger::info("[RTX-StaticTerrain] hashed");
    }
    g.futureGeometryHashes = m_pGeometryWorkers->Schedule([h = t.hashes]() -> GeometryHashes { return h; });
    if (RtxOptions::needsMeshBoundingBox()) {
      const AxisAlignedBoundingBox box { Vector3 { 0.f, 0.f, t.zMin }, Vector3 { t.extent, t.extent, t.zMax } };
      g.futureBoundingBox = m_pGeometryWorkers->Schedule([box]() -> AxisAlignedBoundingBox { return box; });
    }

    DrawCallState s = m_activeDrawCallState;
    s.geometryData = g;
    s.futureSkinningData = Future<SkinningData>();
    s.transformData.objectToWorld = Matrix4();
    s.transformData.objectToView = s.transformData.worldToView;
    if (terrainDetailUvScale() != 1.0f && matchesShaderPrefix(d3d9State().vertexShader->GetCommonShader(), terrainTintShaderNames())) {
      const float k = terrainDetailUvScale();
      s.transformData.textureTransform = Matrix4(Vector4(k, 0.f, 0.f, 0.f), Vector4(0.f, k, 0.f, 0.f), Vector4(0.f, 0.f, 1.f, 0.f), Vector4(0.f, 0.f, 0.f, 1.f));
    }
    DrawParameters params;
    params.instanceCount = 1;
    params.vertexOffset = 0;
    params.firstIndex = 0;
    params.indexCount = t.indexCount;
    while (!m_drawCallStateQueue.push(std::move(s))) {
      Sleep(0);
    }
    m_parent->EmitCs([params, this](DxvkContext* ctx) {
      DrawCallState drawCallState;
      if (m_drawCallStateQueue.pop(drawCallState)) {
        static_cast<RtxContext*>(ctx)->commitGeometryToRT(params, drawCallState);
      }
    });
  }

  void D3D9Rtx::processVertices(const VertexContext vertexContext[caps::MaxStreams], int vertexIndexOffset, RasterGeometry& geoData) {
    DxvkBufferSlice streamCopies[caps::MaxStreams] {};

    // Process vertex buffers from CPU
    for (const auto& element : d3d9State().vertexDecl->GetElements()) {
      // Get vertex context
      const VertexContext& ctx = vertexContext[element.Stream];

      if (ctx.mappedSlice.handle == VK_NULL_HANDLE)
        continue;

      ScopedCpuProfileZoneN("Process Vertices");
      const int32_t vertexOffset = ctx.offset + ctx.stride * vertexIndexOffset;
      const uint32_t numVertexBytes = ctx.stride * geoData.vertexCount;

      // Validating index data here, vertexCount and vertexIndexOffset accounts for the min/max indices
      if (RtxOptions::validateCPUIndexData()) {
        if (ctx.mappedSlice.length < vertexOffset + numVertexBytes) {
          throw DxvkError("Invalid draw call");
        }
      }

      // TODO: Simplify this by refactoring RasterGeometry to contain an array of RasterBuffer's
      RasterBuffer* targetBuffer = nullptr;
      switch (element.Usage) {
      case D3DDECLUSAGE_POSITIONT:
      case D3DDECLUSAGE_POSITION:
        if (element.UsageIndex == 0)
          targetBuffer = &geoData.positionBuffer;
        break;
      case D3DDECLUSAGE_BLENDWEIGHT:
        if (element.UsageIndex == 0)
          targetBuffer = &geoData.blendWeightBuffer;
        break;
      case D3DDECLUSAGE_BLENDINDICES:
        if (element.UsageIndex == 0)
          targetBuffer = &geoData.blendIndicesBuffer;
        break;
      case D3DDECLUSAGE_NORMAL:
        if (element.UsageIndex == 0)
          targetBuffer = &geoData.normalBuffer;
        break;
      case D3DDECLUSAGE_TEXCOORD:
        if (m_texcoordIndex <= MAXD3DDECLUSAGEINDEX && element.UsageIndex == m_texcoordIndex)
          targetBuffer = &geoData.texcoordBuffer;
        break;
      case D3DDECLUSAGE_COLOR:
        if (element.UsageIndex == 0 &&
            !RtxOptions::ignoreAllVertexColorBakedLighting() &&
            !lookupHash(RtxOptions::ignoreBakedLightingTextures(), m_activeDrawCallState.materialData.colorTextures[0].getImageHash())) {
          targetBuffer = &geoData.color0Buffer;
        }
        break;
      }

      if (targetBuffer != nullptr) {
        assert(!targetBuffer->defined());

        // Only do once for each stream
        if (!streamCopies[element.Stream].defined()) {
          // Deep clonning a buffer object is not cheap (320 bytes to copy and other work). Set a min-size threshold.
          const uint32_t kMinSizeToClone = 512;

          // Check if buffer is actualy a d3d9 orphan
          const bool isOrphan = !(ctx.buffer.getSliceHandle() == ctx.mappedSlice);
          const bool canUseBuffer = ctx.canUseBuffer && m_forceGeometryCopy == false;

          if (canUseBuffer && !isOrphan) {
            // Use the buffer directly if it is not an orphan
            if (ctx.pVBO != nullptr && ctx.pVBO->NeedsUpload())
              m_parent->FlushBuffer(ctx.pVBO);

            streamCopies[element.Stream] = ctx.buffer.subSlice(vertexOffset, numVertexBytes);
          } else if (canUseBuffer && numVertexBytes > kMinSizeToClone) {
            // Create a clone for the orphaned physical slice
            auto clone = ctx.buffer.buffer()->clone();
            clone->rename(ctx.mappedSlice);
            streamCopies[element.Stream] = DxvkBufferSlice(clone, ctx.buffer.offset() + vertexOffset, numVertexBytes);
          } else {
            streamCopies[element.Stream] = m_rtStagingData.alloc(CACHE_LINE_SIZE, numVertexBytes);

            // Acquire prevents the staging allocator from re-using this memory
            streamCopies[element.Stream].buffer()->acquire(DxvkAccess::Read);

            memcpy(streamCopies[element.Stream].mapPtr(0), (uint8_t*) ctx.mappedSlice.mapPtr + vertexOffset, numVertexBytes);
          }
        }

        *targetBuffer = RasterBuffer(streamCopies[element.Stream], element.Offset, ctx.stride, DecodeDecltype(D3DDECLTYPE(element.Type)));
        assert(targetBuffer->offset() % 4 == 0);
      }
    }

    applyTerrainTint(vertexContext, vertexIndexOffset, geoData);
  }

  // Session 11: per-vertex terrain tint (rtx.terrainTintShaderNames). AquaMark3's terrain pixel
  // shader is lerp(detail0, detail1, map.a) * map.rgb * ...; Remix only gets the grey detail
  // texture, so the brown/green/grey colour map is lost. Sample it on the CPU at each vertex.
  void D3D9Rtx::applyTerrainTint(const VertexContext vertexContext[caps::MaxStreams], int vertexIndexOffset, RasterGeometry& geoData) {
    const std::string& names = terrainTintShaderNames();
    if (names.empty() || d3d9State().vertexShader.ptr() == nullptr || geoData.vertexCount == 0) {
      return;
    }
    const D3D9CommonShader* vs = d3d9State().vertexShader->GetCommonShader();
    static std::unordered_map<const D3D9CommonShader*, bool> sIsTerrain;
    auto it = sIsTerrain.find(vs);
    if (it == sIsTerrain.end()) {
      bool match = false;
      const std::string vsName = vs->GetName();
      std::stringstream ss(names);
      std::string token;
      while (std::getline(ss, token, ',')) {
        if (!token.empty() && vsName.compare(0, token.size(), token) == 0) match = true;
      }
      it = sIsTerrain.emplace(vs, match).first;
    }
    if (!it->second) {
      return;
    }

    // Colour map: decode subresource 0 once per texture (16/32-bit RGB formats).
    const int32_t stage = terrainTintTextureStage();
    if (stage < 0 || stage >= 16 || d3d9State().textures[stage] == nullptr) return;
    D3D9CommonTexture* tex = GetCommonTexture(d3d9State().textures[stage]);
    if (tex == nullptr || tex->GetImage() == nullptr) return;
    struct DecodedMap { uint32_t w = 0, h = 0; std::vector<uint8_t> rgb; };
    static std::unordered_map<XXH64_hash_t, DecodedMap> sMaps;
    const XXH64_hash_t texHash = tex->GetImage()->getHash();
    auto mit = sMaps.find(texHash);
    if (mit == sMaps.end()) {
      DecodedMap m;
      const auto* d = tex->Desc();
      const bool hasBuffer = tex->GetMapMode() != D3D9_COMMON_TEXTURE_MAP_MODE_NONE && tex->GetBuffer(0) != nullptr;
      DxvkBufferSliceHandle slice{};
      if (hasBuffer) slice = tex->GetMappedSlice(0);
      const uint32_t fmt = uint32_t(d->Format);
      const uint32_t bpp = (fmt == 21 || fmt == 22) ? 4 : (fmt == 23 || fmt == 24 || fmt == 25) ? 2 : 0;
      if (slice.mapPtr != nullptr && bpp != 0 && slice.length >= size_t(d->Width) * d->Height * bpp) {
        m.w = d->Width; m.h = d->Height; m.rgb.resize(size_t(m.w) * m.h * 3);
        const uint8_t* src = static_cast<const uint8_t*>(slice.mapPtr);
        for (size_t i = 0; i < size_t(m.w) * m.h; i++) {
          uint8_t r, g, b;
          if (bpp == 4) { b = src[i * 4 + 0]; g = src[i * 4 + 1]; r = src[i * 4 + 2]; }
          else {
            const uint16_t v = uint16_t(src[i * 2] | (src[i * 2 + 1] << 8));
            if (fmt == 23) { r = uint8_t(((v >> 11) & 31) * 255 / 31); g = uint8_t(((v >> 5) & 63) * 255 / 63); b = uint8_t((v & 31) * 255 / 31); }
            else { r = uint8_t(((v >> 10) & 31) * 255 / 31); g = uint8_t(((v >> 5) & 31) * 255 / 31); b = uint8_t((v & 31) * 255 / 31); }
          }
          m.rgb[i * 3 + 0] = r; m.rgb[i * 3 + 1] = g; m.rgb[i * 3 + 2] = b;
        }
      }
      Logger::info(str::format("[RTX-TerrainTint] colour map 0x", std::hex, texHash, std::dec, " fmt=", fmt, " ",
        d->Width, "x", d->Height, " decoded=", m.w > 0 ? 1 : 0));
      mit = sMaps.emplace(texHash, std::move(m)).first;
    }
    const DecodedMap& map = mit->second;
    if (map.w == 0) return;

    // Session 14: baked terrain light (pixel shader: albedo * (s5.rgb + s5.a * caustics)), same UVs as the colour map.
    struct LightMap { uint32_t w = 0, h = 0; std::vector<uint8_t> rgba; };
    static std::unordered_map<XXH64_hash_t, LightMap> sLightMaps;
    const LightMap* light = nullptr;
    const int32_t lmStage = terrainLightmapTextureStage();
    if (lmStage >= 0 && lmStage < 16 && d3d9State().textures[lmStage] != nullptr) {
      D3D9CommonTexture* lt = GetCommonTexture(d3d9State().textures[lmStage]);
      if (lt != nullptr && lt->GetImage() != nullptr) {
        const XXH64_hash_t lh = lt->GetImage()->getHash();
        auto lit = sLightMaps.find(lh);
        if (lit == sLightMaps.end()) {
          LightMap m;
          const auto* d = lt->Desc();
          DxvkBufferSliceHandle slice{};
          if (lt->GetMapMode() != D3D9_COMMON_TEXTURE_MAP_MODE_NONE && lt->GetBuffer(0) != nullptr) slice = lt->GetMappedSlice(0);
          const uint32_t fmt = uint32_t(d->Format), w = d->Width, ht = d->Height;
          const bool dxt1 = fmt == MAKEFOURCC('D','X','T','1'), dxt3 = fmt == MAKEFOURCC('D','X','T','3'), dxt5 = fmt == MAKEFOURCC('D','X','T','5');
          const uint32_t bpp = (fmt == 21 || fmt == 22) ? 4 : (fmt >= 23 && fmt <= 26) ? 2 : 0;
          const size_t need = bpp ? size_t(w) * ht * bpp : size_t((w + 3) / 4) * ((ht + 3) / 4) * (dxt1 ? 8 : 16);
          if (slice.mapPtr != nullptr && (bpp || dxt1 || dxt3 || dxt5) && slice.length >= need) {
            m.w = w; m.h = ht; m.rgba.assign(size_t(w) * ht * 4, 255);
            const uint8_t* src = static_cast<const uint8_t*>(slice.mapPtr);
            auto from565 = [](uint16_t v, int* o) { o[0] = ((v >> 11) & 31) * 255 / 31; o[1] = ((v >> 5) & 63) * 255 / 63; o[2] = (v & 31) * 255 / 31; };
            if (bpp) {
              for (size_t i = 0; i < size_t(w) * ht; i++) {
                int o[4] = { 0, 0, 0, 255 };
                if (bpp == 4) { o[2] = src[i * 4]; o[1] = src[i * 4 + 1]; o[0] = src[i * 4 + 2]; if (fmt == 21) o[3] = src[i * 4 + 3]; }
                else {
                  const uint16_t v = uint16_t(src[i * 2] | (src[i * 2 + 1] << 8));
                  if (fmt == 23) from565(v, o);
                  else if (fmt == 26) { o[0] = ((v >> 8) & 15) * 17; o[1] = ((v >> 4) & 15) * 17; o[2] = (v & 15) * 17; o[3] = (v >> 12) * 17; }
                  else { o[0] = ((v >> 10) & 31) * 255 / 31; o[1] = ((v >> 5) & 31) * 255 / 31; o[2] = (v & 31) * 255 / 31; if (fmt == 25) o[3] = (v >> 15) * 255; }
                }
                for (int k = 0; k < 4; k++) m.rgba[i * 4 + k] = uint8_t(o[k]);
              }
            } else {
              const uint32_t bs = dxt1 ? 8 : 16;
              for (uint32_t by = 0; by < (ht + 3) / 4; by++) for (uint32_t bx = 0; bx < (w + 3) / 4; bx++) {
                const uint8_t* b = src + (size_t(by) * ((w + 3) / 4) + bx) * bs;
                const uint8_t* cb = dxt1 ? b : b + 8;
                const uint16_t c0 = uint16_t(cb[0] | (cb[1] << 8)), c1 = uint16_t(cb[2] | (cb[3] << 8));
                int pal[4][3]; from565(c0, pal[0]); from565(c1, pal[1]);
                for (int k = 0; k < 3; k++) {
                  if (!dxt1 || c0 > c1) { pal[2][k] = (2 * pal[0][k] + pal[1][k]) / 3; pal[3][k] = (pal[0][k] + 2 * pal[1][k]) / 3; }
                  else { pal[2][k] = (pal[0][k] + pal[1][k]) / 2; pal[3][k] = 0; }
                }
                const uint32_t ci = cb[4] | (cb[5] << 8) | (cb[6] << 16) | (uint32_t(cb[7]) << 24);
                int al[8] = { b[0], b[1] };
                uint64_t ai = 0;
                if (dxt5) {
                  for (int k = 2; k < 8; k++) al[k] = al[0] > al[1] ? ((8 - k) * al[0] + (k - 1) * al[1]) / 7 : (k < 6 ? ((6 - k) * al[0] + (k - 1) * al[1]) / 5 : (k == 6 ? 0 : 255));
                  for (int k = 0; k < 6; k++) ai |= uint64_t(b[2 + k]) << (8 * k);
                }
                for (uint32_t p = 0; p < 16; p++) {
                  const uint32_t x = bx * 4 + (p & 3), y = by * 4 + (p >> 2);
                  if (x >= w || y >= ht) continue;
                  uint8_t* o = &m.rgba[(size_t(y) * w + x) * 4];
                  const int* q = pal[(ci >> (2 * p)) & 3];
                  o[0] = uint8_t(q[0]); o[1] = uint8_t(q[1]); o[2] = uint8_t(q[2]);
                  if (dxt3) o[3] = uint8_t(((b[p >> 1] >> ((p & 1) * 4)) & 15) * 17);
                  else if (dxt5) o[3] = uint8_t(al[(ai >> (3 * p)) & 7]);
                }
              }
            }
          }
          Logger::info(str::format("[RTX-TerrainLight] light map 0x", std::hex, lh, " fmt=0x", fmt, std::dec, " ", w, "x", ht, " decoded=", m.w > 0 ? 1 : 0));
          if (m.w > 0 && !terrainDumpPath().empty()) {
            std::ofstream f(str::format(terrainDumpPath(), "-light-", std::hex, lh, ".bin"), std::ios::binary);
            f.write(reinterpret_cast<const char*>(&m.w), 4); f.write(reinterpret_cast<const char*>(&m.h), 4);
            f.write(reinterpret_cast<const char*>(m.rgba.data()), m.rgba.size());
          }
          lit = sLightMaps.emplace(lh, std::move(m)).first;
        }
        if (lit->second.w > 0) light = &lit->second;
      }
    }
    const float lightStrength = light != nullptr ? std::clamp(terrainLightmapStrength(), 0.f, 1.f) : 0.f;
    const float lightScale = std::max(terrainLightmapScale(), 0.f);

    // Input texcoord with the requested usage index (FLOAT2).
    const int32_t tcIndex = terrainTintTexcoordIndex();
    for (const auto& element : d3d9State().vertexDecl->GetElements()) {
      if (element.Usage != D3DDECLUSAGE_TEXCOORD || int32_t(element.UsageIndex) != tcIndex || element.Type != D3DDECLTYPE_FLOAT2) continue;
      const VertexContext& ctx = vertexContext[element.Stream];
      if (ctx.mappedSlice.mapPtr == nullptr) return;
      const int64_t vertexOffset = int64_t(ctx.offset) + int64_t(ctx.stride) * vertexIndexOffset;
      if (vertexOffset < 0 || ctx.mappedSlice.length < size_t(vertexOffset) + size_t(ctx.stride) * geoData.vertexCount) return;
      const uint8_t* base = static_cast<const uint8_t*>(ctx.mappedSlice.mapPtr) + vertexOffset + element.Offset;

      DxvkBufferSlice out = m_rtStagingData.alloc(CACHE_LINE_SIZE, geoData.vertexCount * 4);
      out.buffer()->acquire(DxvkAccess::Read);
      uint8_t* dst = static_cast<uint8_t*>(out.mapPtr(0));
      const float scale = std::max(terrainTintScale(), 0.f);

      if (!terrainDumpPath().empty()) {
        // Diagnostic: position, normal, map UV of each distinct terrain draw (first vertex + count as key).
        const D3DVERTEXELEMENT9 *pe = nullptr, *ne = nullptr;
        for (const auto& e : d3d9State().vertexDecl->GetElements()) {
          if (e.UsageIndex == 0 && e.Type == D3DDECLTYPE_FLOAT3 && e.Usage == D3DDECLUSAGE_POSITION) pe = &e;
          if (e.UsageIndex == 0 && e.Type == D3DDECLTYPE_FLOAT3 && e.Usage == D3DDECLUSAGE_NORMAL) ne = &e;
        }
        if (pe != nullptr && ne != nullptr && pe->Stream == element.Stream && ne->Stream == element.Stream) {
          const uint8_t* vb = base - element.Offset;
          static std::unordered_set<XXH64_hash_t> sDumped;
          const XXH64_hash_t key = XXH3_64bits(vb, size_t(ctx.stride) * std::min<uint32_t>(geoData.vertexCount, 8)) + geoData.vertexCount;
          if (sDumped.size() < 3000 && sDumped.insert(key).second) {
            std::ofstream f(terrainDumpPath() + "-verts.bin", std::ios::binary | (sDumped.size() == 1 ? std::ios::trunc : std::ios::app));
            for (uint32_t v = 0; v < geoData.vertexCount; v++) {
              const char* p = reinterpret_cast<const char*>(vb + size_t(ctx.stride) * v);
              f.write(p + pe->Offset, 12); f.write(p + ne->Offset, 12); f.write(p + element.Offset, 8);
            }
          }
        }
      }
      auto texel = [&](int32_t x, int32_t y, int c) {
        x = std::clamp<int32_t>(x, 0, int32_t(map.w) - 1);
        y = std::clamp<int32_t>(y, 0, int32_t(map.h) - 1);
        return float(map.rgb[(size_t(y) * map.w + x) * 3 + c]);
      };
      double sum[3] = { 0, 0, 0 };
      for (uint32_t v = 0; v < geoData.vertexCount; v++) {
        float uv[2];
        memcpy(uv, base + size_t(ctx.stride) * v, sizeof(uv));
        const float fx = uv[0] * map.w - 0.5f, fy = uv[1] * map.h - 0.5f;
        const int32_t x0 = int32_t(std::floor(fx)), y0 = int32_t(std::floor(fy));
        const float tx = fx - x0, ty = fy - y0;
        float rgb[3];
        for (int c = 0; c < 3; c++) {
          const float a = texel(x0, y0, c) * (1 - tx) + texel(x0 + 1, y0, c) * tx;
          const float b = texel(x0, y0 + 1, c) * (1 - tx) + texel(x0 + 1, y0 + 1, c) * tx;
          float lightFactor = 1.f;
          if (lightStrength > 0.f) {
            const float lx = uv[0] * light->w - 0.5f, ly = uv[1] * light->h - 0.5f;
            const int32_t ix = int32_t(std::floor(lx)), iy = int32_t(std::floor(ly));
            auto lt = [&](int32_t x, int32_t y) {
              x = std::clamp<int32_t>(x, 0, int32_t(light->w) - 1); y = std::clamp<int32_t>(y, 0, int32_t(light->h) - 1);
              return float(light->rgba[(size_t(y) * light->w + x) * 4 + c]) / 255.f;
            };
            const float u = lx - ix, w = ly - iy;
            const float l = (lt(ix, iy) * (1 - u) + lt(ix + 1, iy) * u) * (1 - w) + (lt(ix, iy + 1) * (1 - u) + lt(ix + 1, iy + 1) * u) * w;
            lightFactor = 1.f + (l * lightScale - 1.f) * lightStrength;
          }
          rgb[c] = RtxOptions::terrainMapExtent() > 0.f ? 255.f : std::clamp((a * (1 - ty) + b * ty) * scale * lightFactor, 0.f, 255.f);
          sum[c] += rgb[c];
        }
        dst[v * 4 + 0] = uint8_t(rgb[2] + 0.5f); // B8G8R8A8
        dst[v * 4 + 1] = uint8_t(rgb[1] + 0.5f);
        dst[v * 4 + 2] = uint8_t(rgb[0] + 0.5f);
        dst[v * 4 + 3] = 255;
      }
      geoData.color0Buffer = RasterBuffer(out, 0, 4, VK_FORMAT_B8G8R8A8_UNORM);
      static uint32_t sLogged = 0;
      if (sLogged++ < 10) {
        Logger::info(str::format("[RTX-TerrainTint] draw verts=", geoData.vertexCount, " avgTint=(",
          sum[0] / geoData.vertexCount, ",", sum[1] / geoData.vertexCount, ",", sum[2] / geoData.vertexCount, ")"));
      }
      return;
    }
  }

  bool D3D9Rtx::processRenderState() {
    DrawCallTransforms& transformData = m_activeDrawCallState.transformData;

    // When games use vertex shaders, the object to world transforms can be unreliable, and so we can ignore them.
    const bool useObjectToWorldTransform = !m_parent->UseProgrammableVS() || (m_parent->UseProgrammableVS() && useVertexCapture() && useWorldMatricesForShaders());
    transformData.objectToWorld = useObjectToWorldTransform ? d3d9State().transforms[GetTransformIndex(D3DTS_WORLD)] : Matrix4();

    transformData.worldToView = d3d9State().transforms[GetTransformIndex(D3DTS_VIEW)];
    transformData.viewToProjection = d3d9State().transforms[GetTransformIndex(D3DTS_PROJECTION)];

    // Workaround for games whose vertex shader computes a fused world-view-projection matrix
    // internally and never calls SetTransform(D3DTS_PROJECTION, ...), leaving the fixed-function
    // state (and thus the two lines above) at D3D9's identity default. See rtx.conf options
    // rtx.vertexShaderCameraConstantIndex and rtx.vertexShaderCameraShaderHashes.
    //
    // Scoped to a hash allowlist of camera shaders rather than applied to every vertex-shader
    // draw call: many other shaders reuse the same constant register for unrelated (non-camera)
    // data, and substituting their output corrupted those draws (visible flashing).
    const int32_t vsCameraConstIdx = vertexShaderCameraConstantIndex();
    const D3D9CommonShader* commonVertexShader = d3d9State().vertexShader.ptr() != nullptr
      ? d3d9State().vertexShader->GetCommonShader() : nullptr;
    const size_t currentVsHash = commonVertexShader != nullptr
      ? DxvkShader::getHash(commonVertexShader->GetShader(D3D9ShaderPermutations::None)) : 0;

    // EXPERIMENTAL (not the final fix): cache register c2 from the particle shader hash
    // 2908436190680258092, found via runtime frame-diffing. Candidate camera position or a
    // closely related vector (see KRASS engine paper, docs/).
    static Vector3 sExperimentalLastC2 = Vector3(0.0f);
    {
      constexpr size_t kProbeShaderHash = 2908436190680258092ull;
      if (currentVsHash == kProbeShaderHash) {
        const auto& probeFConsts = d3d9State().vsConsts.fConsts;
        constexpr uint32_t kProbeFConstsCount = sizeof(probeFConsts) / sizeof(probeFConsts[0]);
        if (2 < kProbeFConstsCount) {
          sExperimentalLastC2 = probeFConsts[2].xyz();
        }
      }
    }
    static Vector3 sExperimentalViewDir = Vector3(0.0f, 1.0f, 0.0f);
    {
      constexpr size_t kViewDirShaderHash = 2977819946212767965ull;
      if (currentVsHash == kViewDirShaderHash) {
        const auto& dirFConsts = d3d9State().vsConsts.fConsts;
        constexpr uint32_t kDirFConstsCount = sizeof(dirFConsts) / sizeof(dirFConsts[0]);
        if (2 < kDirFConstsCount) {
          sExperimentalViewDir = dirFConsts[2].xyz();
        }
      }
    }

    if (m_parent->UseProgrammableVS() && commonVertexShader != nullptr) {
      // Logged once per distinct vertex shader seen, so the real camera shaders' hashes can be
      // identified (cross-referenced against DXVK_SHADER_DUMP_PATH disassembly for the
      // "m4x4 oPos, v0, cN" pattern) and pasted into rtx.vertexShaderCameraShaderHashes.
      static std::unordered_set<size_t> loggedVertexShaderHashes;
      if (loggedVertexShaderHashes.insert(currentVsHash).second) {
        Logger::info(str::format(
          "[RTX-CameraConst-Debug] vertex shader hash=", currentVsHash,
          " name=", commonVertexShader->GetName()));
      }
    }

    // Parsed once from the comma-separated rtx.vertexShaderCameraShaderHashes config string.
    // Populated for AquaMark3 by cross-referencing every vertex shader hash seen during a capture
    // run against DXVK_SHADER_DUMP_PATH disassembly, keeping only shaders that compute oPos via
    // "m4x4 oPos, v0, c3" (149 candidates had register c3 feed oPos; of the ones actually seen in
    // one captured run, 40 matched that exact pattern and 15 did not -- those 15 reuse c3 for
    // unrelated per-draw data and must NOT get the substitution, or their geometry is corrupted).
    static const std::unordered_set<size_t> cameraShaderHashes = []() {
      std::unordered_set<size_t> hashes;
      std::stringstream ss(vertexShaderCameraShaderHashes());
      std::string token;
      while (std::getline(ss, token, ',')) {
        if (!token.empty()) {
          hashes.insert(size_t(std::strtoull(token.c_str(), nullptr, 10)));
        }
      }
      return hashes;
    }();

    const bool isConfiguredCameraShader = cameraShaderHashes.count(currentVsHash) != 0;

    // Session 11: the real camera, solved from a draw through a world-space shader (no object
    // transform, e.g. AquaMark3's terrain shader VS_3daab3ef). Its fused WVP rows are P * V; the
    // game's projection has x scale 1.0, y scale 1.3333 and w = view z, so V's rows are
    // c[idx]/1, c[idx+1]/1.3333 and c[idx+3], and eye = -R^T t. Verified in run 59: the solved eye
    // equals the shader's own camera constant (c2) to float precision, rows orthonormal to 1e-7.
    // (The older "view direction" from the fern shader's c2 is actually a position.)
    static bool sWorldCamValid = false;
    static Vector3 sWorldCamX(1.f, 0.f, 0.f), sWorldCamY(0.f, 0.f, 1.f), sWorldCamZ(0.f, 1.f, 0.f), sWorldCamEye(0.f);
    static uint64_t sWorldCamFrame = 0;
    static float sWorldCamScaleX = 1.f, sWorldCamScaleY = 1.333333f; // projection scales; the game zooms in some shots (session 14)
    if (m_parent->UseProgrammableVS() && commonVertexShader != nullptr && vsCameraConstIdx >= 0 && uint32_t(vsCameraConstIdx) + 3 < 256) {
      static std::unordered_map<const D3D9CommonShader*, bool> sIsWorldCamShader;
      auto it = sIsWorldCamShader.find(commonVertexShader);
      if (it == sIsWorldCamShader.end()) {
        bool match = false;
        const std::string vsName = commonVertexShader->GetName();
        std::stringstream ss(cameraFromWorldShaderNames());
        std::string token;
        while (std::getline(ss, token, ',')) {
          if (!token.empty() && vsName.compare(0, token.size(), token) == 0) {
            match = true;
          }
        }
        it = sIsWorldCamShader.emplace(commonVertexShader, match).first;
        if (match) {
          Logger::info(str::format("[RTX-WorldCam] camera source shader: ", vsName));
        }
      }
      if (it->second) {
        const auto& fConsts = d3d9State().vsConsts.fConsts;
        const Vector4& r0 = fConsts[vsCameraConstIdx + 0];
        const Vector4& r1 = fConsts[vsCameraConstIdx + 1];
        const Vector4& rw = fConsts[vsCameraConstIdx + 3];
        // Session 14: the view rows are unit length, so the row lengths are the projection scales. With the fixed 1.0 / 1.3333 the camera was
        // rejected while the game zooms (e.g. game frames ~3340-3406) and the world was rebuilt around an old camera.
        const float scaleX = std::max(length(Vector3(r0.x, r0.y, r0.z)), 1e-6f);
        const float scaleY = std::max(length(Vector3(r1.x, r1.y, r1.z)), 1e-6f);
        const Vector3 Rx = Vector3(r0.x, r0.y, r0.z) / scaleX;
        const Vector3 Ry = Vector3(r1.x, r1.y, r1.z) / scaleY;
        const Vector3 Rz = Vector3(rw.x, rw.y, rw.z);
        const Vector3 t(r0.w / scaleX, r1.w / scaleY, rw.w);
        const float orthoErr = std::abs(length(Rx) - 1.f) + std::abs(length(Ry) - 1.f) + std::abs(length(Rz) - 1.f) +
                               std::abs(dot(Rx, Ry)) + std::abs(dot(Ry, Rz)) + std::abs(dot(Rx, Rz));
        const Vector3 solvedEye = -(Rx * t.x + Ry * t.y + Rz * t.z);
        const float eyeErr = length(solvedEye - Vector3(fConsts[2].x, fConsts[2].y, fConsts[2].z)); // c2 = camera position of the game
        const bool mainProjection = std::abs(scaleY / scaleX - 1.333333f) < 0.01f && scaleX > 0.3f && scaleX < 20.f;
        if (orthoErr < 0.01f && mainProjection && eyeErr < 1.f) {
          sWorldCamX = Rx; sWorldCamY = Ry; sWorldCamZ = Rz;
          sWorldCamEye = solvedEye;
          if (std::abs(scaleX - sWorldCamScaleX) > 0.05f) {
            static uint32_t sZoomLogged = 0;
            if (sZoomLogged++ < 200) Logger::info(str::format("[RTX-WorldCam] zoom frame=", GetReflexFrameId(), " scaleX ", sWorldCamScaleX, " -> ", scaleX));
          }
          sWorldCamScaleX = scaleX; sWorldCamScaleY = scaleY;
          sWorldCamValid = true;
          sWorldCamFrame = GetReflexFrameId();
        }
        static uint64_t sLastLog = ~uint64_t(0);
        const uint64_t f = GetReflexFrameId();
        if (f != sLastLog && (f % 300) == 0) {
          sLastLog = f;
          Logger::info(str::format("[RTX-WorldCam] frame=", f, " eye=(", sWorldCamEye.x, ",", sWorldCamEye.y, ",", sWorldCamEye.z,
            ") fwd=(", sWorldCamZ.x, ",", sWorldCamZ.y, ",", sWorldCamZ.z, ") orthoErr=", orthoErr, " scale=", scaleX, "/", scaleY, " eyeErr=", eyeErr, " age=", GetReflexFrameId() - sWorldCamFrame, " groundC2=(", fConsts[2].x, ",", fConsts[2].y, ",", fConsts[2].z, ")"));
        }
      }
    }

    if (m_parent->UseProgrammableVS() && vsCameraConstIdx >= 0 && isConfiguredCameraShader) {
      const auto& fConsts = d3d9State().vsConsts.fConsts;
      constexpr uint32_t kFConstsCount = sizeof(fConsts) / sizeof(fConsts[0]);
      if (uint32_t(vsCameraConstIdx) + 3 < kFConstsCount) {
        {
          // EXPERIMENTAL: freeze viewToProjection to the first sample seen each frame,
          // instead of re-reading the churning per-object c3-c6 on every draw call.
          static uint64_t sFrozenProjFrameId = ~uint64_t(0);
          static Matrix4 sFrozenProj;
          constexpr size_t kPinnedReferenceShaderHash = 2907443848177660513ull;
          const uint64_t curFrameId = GetReflexFrameId();
          if (curFrameId != sFrozenProjFrameId && currentVsHash == kPinnedReferenceShaderHash) {
            sFrozenProjFrameId = curFrameId;
            sFrozenProj = Matrix4(
              fConsts[vsCameraConstIdx + 0],
              fConsts[vsCameraConstIdx + 1],
              fConsts[vsCameraConstIdx + 2],
              fConsts[vsCameraConstIdx + 3]);
          }
          // Session 8: measured from bench-time c3..c6 WVP samples (468 draws): x scale exactly
          // 1.0 and y scale 1.3333 relative to the w row, i.e. the game's real projection is
          // fovX 90 deg / fovY 73.74 deg, 4:3, near 1, far ~10000. The session-5 placeholder was
          // fovY 60 deg (1.299/1.732), which squashed the reconstructed world by ~23%.
          const Matrix4 sCleanProj(
            Vector4(sWorldCamScaleX, 0.0f, 0.0f, 0.0f),
            Vector4(0.0f, sWorldCamScaleY, 0.0f, 0.0f),
            Vector4(0.0f, 0.0f, 1.0001f, 1.0f),
            Vector4(0.0f, 0.0f, -1.0001f, 0.0f));
          transformData.viewToProjection = sCleanProj;
        }
        {
          const bool useWorldCam = sWorldCamValid && !cameraFromWorldShaderNames().empty();
          const Vector3& eye = useWorldCam ? sWorldCamEye : sExperimentalLastC2;
          Vector3 zaxis = safeNormalize(sExperimentalViewDir, Vector3(0.0f, 1.0f, 0.0f));
          const Vector3 worldUp(0.0f, 0.0f, 1.0f);
          Vector3 xaxis = safeNormalize(cross(worldUp, zaxis), Vector3(1.0f, 0.0f, 0.0f));
          Vector3 yaxis = cross(zaxis, xaxis);
          if (useWorldCam) {
            xaxis = sWorldCamX; yaxis = sWorldCamY; zaxis = sWorldCamZ;
          }
          // Session 14 diagnostic: every draw of the flyer in the first chapter, with the age of the camera it is placed with
          if (RtxOptions::spriteLogInterval() > 0) {
            XXH64_hash_t h[2] = { 0, 0 };
            for (uint32_t s = 0; s < 2; s++) {
              D3D9CommonTexture* tex = d3d9State().textures[s] != nullptr ? GetCommonTexture(d3d9State().textures[s]) : nullptr;
              if (tex != nullptr && tex->GetImage() != nullptr) h[s] = tex->GetImage()->getHash();
            }
            for (uint32_t s = 0; s < 2; s++) {
              const uint32_t top = uint32_t(h[s] >> 32);
              if (top == 0xC8CF6796u || top == 0x5E17D34Bu || top == 0xCBCC8A1Au || top == 0xF25565F9u || top == 0x0EBA6D50u || top == 0x703FEE89u) {
                const auto& c = d3d9State().vsConsts.fConsts;
                const float cx = c[vsCameraConstIdx].w, cy = c[vsCameraConstIdx + 1].w / 1.333333f, cw = c[vsCameraConstIdx + 3].w;
                const Vector3 world = eye + xaxis * cx + yaxis * cy + zaxis * cw;
                Logger::info(str::format("[RTX-Flyer] f=", GetReflexFrameId(), " tex=", std::hex, top, std::dec, " ", commonVertexShader->GetName().substr(0, 11),
                  " age=", GetReflexFrameId() - sWorldCamFrame, " prims=", d3d9State().renderStates[D3DRS_ALPHABLENDENABLE], ":", d3d9State().renderStates[D3DRS_DESTBLEND],
                  " view=", cx, ",", cy, ",", cw, " world=", world.x, ",", world.y, ",", world.z, " eye=", eye.x, ",", eye.y, ",", eye.z));
                break;
              }
            }
          }
          transformData.worldToView = Matrix4(
            Vector4(xaxis.x, yaxis.x, zaxis.x, 0.0f),
            Vector4(xaxis.y, yaxis.y, zaxis.y, 0.0f),
            Vector4(xaxis.z, yaxis.z, zaxis.z, 0.0f),
            Vector4(
              -(xaxis.x*eye.x + xaxis.y*eye.y + xaxis.z*eye.z),
              -(yaxis.x*eye.x + yaxis.y*eye.y + yaxis.z*eye.z),
              -(zaxis.x*eye.x + zaxis.y*eye.y + zaxis.z*eye.z),
              1.0f));
        }
        static uint64_t sSubCallCounter = 0;
        sSubCallCounter++;
        // Session 8: the first 400 calls are all loading-screen/menu draws; also sample every
        // 5000th call so bench-time camera matrices get logged (for the real FOV/aspect).
        if ((sSubCallCounter >= 1 && sSubCallCounter <= 400) || (sSubCallCounter % 5000) == 0) {
          const auto& o2w = transformData.objectToWorld;
          Logger::info(str::format(
            "[RTX-Decompose] call=", sSubCallCounter, " hash=", currentVsHash,
            " WVP_r0=(", fConsts[vsCameraConstIdx + 0].x, ",", fConsts[vsCameraConstIdx + 0].y, ",", fConsts[vsCameraConstIdx + 0].z, ",", fConsts[vsCameraConstIdx + 0].w, ")",
            " WVP_r1=(", fConsts[vsCameraConstIdx + 1].x, ",", fConsts[vsCameraConstIdx + 1].y, ",", fConsts[vsCameraConstIdx + 1].z, ",", fConsts[vsCameraConstIdx + 1].w, ")",
            " WVP_r2=(", fConsts[vsCameraConstIdx + 2].x, ",", fConsts[vsCameraConstIdx + 2].y, ",", fConsts[vsCameraConstIdx + 2].z, ",", fConsts[vsCameraConstIdx + 2].w, ")",
            " WVP_r3=(", fConsts[vsCameraConstIdx + 3].x, ",", fConsts[vsCameraConstIdx + 3].y, ",", fConsts[vsCameraConstIdx + 3].z, ",", fConsts[vsCameraConstIdx + 3].w, ")",
            " O2W_r0=(", o2w[0].x, ",", o2w[0].y, ",", o2w[0].z, ",", o2w[0].w, ")",
            " O2W_r1=(", o2w[1].x, ",", o2w[1].y, ",", o2w[1].z, ",", o2w[1].w, ")",
            " O2W_r2=(", o2w[2].x, ",", o2w[2].y, ",", o2w[2].z, ",", o2w[2].w, ")",
            " O2W_r3=(", o2w[3].x, ",", o2w[3].y, ",", o2w[3].z, ",", o2w[3].w, ")"));
        }
        ONCE(Logger::info(str::format(
          "[RTX-CameraConst-Debug] substituting camera matrix from hash=", currentVsHash,
          " idx=", vsCameraConstIdx,
          " c0=(", fConsts[vsCameraConstIdx + 0].x, ",", fConsts[vsCameraConstIdx + 0].y, ",", fConsts[vsCameraConstIdx + 0].z, ",", fConsts[vsCameraConstIdx + 0].w, ")",
          " c1=(", fConsts[vsCameraConstIdx + 1].x, ",", fConsts[vsCameraConstIdx + 1].y, ",", fConsts[vsCameraConstIdx + 1].z, ",", fConsts[vsCameraConstIdx + 1].w, ")",
          " c2=(", fConsts[vsCameraConstIdx + 2].x, ",", fConsts[vsCameraConstIdx + 2].y, ",", fConsts[vsCameraConstIdx + 2].z, ",", fConsts[vsCameraConstIdx + 2].w, ")",
          " c3=(", fConsts[vsCameraConstIdx + 3].x, ",", fConsts[vsCameraConstIdx + 3].y, ",", fConsts[vsCameraConstIdx + 3].z, ",", fConsts[vsCameraConstIdx + 3].w, ")")));
      }
    }

    // Session 4/5: runtime constant-register stability diffing. Instead of guessing which
    // constant register (or which global object feeding a constant register) is the camera from
    // static analysis, directly observe which registers stay identical across every draw call
    // within a single frame. A genuine per-frame camera register cannot change within a frame;
    // per-object data (like the c3-c6 WVP matrix already ruled out in session 3) will.
    //
    // Scoped to the same camera-pattern shader hash allowlist as the existing substitution logic
    // above, and limited to the first kFrameDiffFrameLimit frames, to keep log volume bounded.
    // Session 5 continued: KRASS engine paper (Direct3D ShaderX, "Visualization with the Krass
    // Game Engine", p.460) confirms camera position is an explicit (x,y,z) world-space vector
    // fed into fog/particle vertex shaders specifically -- not necessarily shaders matching the
    // c3-c6 oPos pattern this allowlist was built from. Widened to scan EVERY vertex shader's
    // constants, keyed per-shader-hash (a single global state would conflate different shaders'
    // constants). Bounded to kFrameDiffMaxTrackedShaders distinct hashes to avoid unbounded
    // memory/log growth.
    if (m_parent->UseProgrammableVS() && commonVertexShader != nullptr) {
      constexpr uint32_t kFrameDiffRegisterCount = 256;  // covers the full D3D9 VS float-constant range
      constexpr uint64_t kFrameDiffFrameLimit = 600;
      constexpr size_t kFrameDiffMaxTrackedShaders = 64;
      // Skip this many seconds of wall-clock time after this logging path first activates,
      // before starting to capture -- the menu/loading screen uses the same shaders and was
      // polluting earlier captures (confirmed via remix-dxvk.log timestamps: first capture
      // landed ~18-22s after device creation, well before the real benchmark device re-creation
      // ~85s later).
      constexpr double kFrameDiffStartupDelaySeconds = 30.0;
      const auto& fConsts = d3d9State().vsConsts.fConsts;
      constexpr uint32_t kFConstsCount = sizeof(fConsts) / sizeof(fConsts[0]);
      constexpr uint32_t kRegLimit = kFrameDiffRegisterCount < kFConstsCount ? kFrameDiffRegisterCount : kFConstsCount;

      struct FrameDiffState {
        uint64_t frameId = ~uint64_t(0);
        uint64_t frameCount = 0;
        uint32_t drawCallsThisFrame = 0;
        Vector4 firstValue[kFrameDiffRegisterCount];
        bool dirty[kFrameDiffRegisterCount] = {};
        bool seen = false;
      };
      static std::unordered_map<size_t, FrameDiffState> sDiffStates;
      static std::chrono::steady_clock::time_point sFirstActivation;
      static bool sFirstActivationSet = false;

      if (!sFirstActivationSet) {
        sFirstActivation = std::chrono::steady_clock::now();
        sFirstActivationSet = true;
      }
      const double secondsSinceActivation = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - sFirstActivation).count();

      if (secondsSinceActivation >= kFrameDiffStartupDelaySeconds) {
        auto it = sDiffStates.find(currentVsHash);
        if (it == sDiffStates.end()) {
          if (sDiffStates.size() < kFrameDiffMaxTrackedShaders) {
            it = sDiffStates.emplace(currentVsHash, FrameDiffState{}).first;
          }
        }
        if (it != sDiffStates.end()) {
          FrameDiffState& sDiffState = it->second;
          const uint64_t currentFrameId = GetReflexFrameId();

          if (currentFrameId != sDiffState.frameId) {
            // Frame boundary: log the previous frame's stable-register summary before resetting.
            if (sDiffState.seen && sDiffState.frameCount < kFrameDiffFrameLimit) {
              std::stringstream nontrivial;
              uint32_t stableCount = 0;
              for (uint32_t i = 0; i < kRegLimit; i++) {
                if (!sDiffState.dirty[i]) {
                  stableCount++;
                  const Vector4& v = sDiffState.firstValue[i];
                  const bool isZero = v.x == 0.0f && v.y == 0.0f && v.z == 0.0f && v.w == 0.0f;
                  const bool isOne = v.x == 1.0f && v.y == 1.0f && v.z == 1.0f && v.w == 1.0f;
                  if (!isZero && !isOne) {
                    if (!nontrivial.str().empty()) nontrivial << " ";
                    nontrivial << "c" << i << "=(" << v.x << "," << v.y << "," << v.z << "," << v.w << ")";
                  }
                }
              }
              Logger::info(str::format(
                "[RTX-FrameDiff2] hash=", currentVsHash,
                " frame=", sDiffState.frameId,
                " drawCalls=", sDiffState.drawCallsThisFrame,
                " stableCount=", stableCount,
                " nontrivialStable={", nontrivial.str(), "}"));
            }
            sDiffState.frameId = currentFrameId;
            sDiffState.drawCallsThisFrame = 0;
            sDiffState.seen = true;
            for (uint32_t i = 0; i < kRegLimit; i++) {
              sDiffState.dirty[i] = false;
            }
            sDiffState.frameCount++;
          }

          if (sDiffState.frameCount <= kFrameDiffFrameLimit) {
            sDiffState.drawCallsThisFrame++;
            for (uint32_t i = 0; i < kRegLimit; i++) {
              if (sDiffState.drawCallsThisFrame == 1) {
                sDiffState.firstValue[i] = fConsts[i];
              } else if (!sDiffState.dirty[i]) {
                const Vector4& a = sDiffState.firstValue[i];
                const Vector4& b = fConsts[i];
                if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) {
                  sDiffState.dirty[i] = true;
                }
              }
            }
          }
        }
      }
    }
    // Session 14: flare sprites (rtx.spritePullShaderNames) sit inside the hull they belong to.
    m_spritePullScale = 1.0f;
    if (spritePullDistance() > 0.f && m_parent->UseProgrammableVS() && commonVertexShader != nullptr && isConfiguredCameraShader) {
      static std::unordered_map<const D3D9CommonShader*, bool> sIsPulled;
      auto pit = sIsPulled.find(commonVertexShader);
      if (pit == sIsPulled.end()) {
        bool match = false;
        const std::string vsName = commonVertexShader->GetName();
        std::stringstream ss(spritePullShaderNames());
        std::string token;
        while (std::getline(ss, token, ',')) {
          if (!token.empty() && vsName.compare(0, token.size(), token) == 0) match = true;
        }
        pit = sIsPulled.emplace(commonVertexShader, match).first;
      }
      const int32_t wvp = effectLightWvpConstantIndex();
      if (pit->second && wvp >= 0 && wvp + 3 < 256) {
        const float w = d3d9State().vsConsts.fConsts[wvp + 3].w; // view depth of the sprite centre
        if (w > 1.f) {
          m_spritePullScale = std::max(0.5f, (w - spritePullDistance()) / w);
        }
        static uint32_t sPullLogged = 0;
        if (sPullLogged < 40) {
          sPullLogged++;
          Logger::info(str::format("[RTX-SpritePull] w=", w, " scale=", m_spritePullScale,
            " zenable=", d3d9State().renderStates[D3DRS_ZENABLE], " zfunc=", d3d9State().renderStates[D3DRS_ZFUNC]));
        }
      }
    }

    transformData.objectToView = transformData.worldToView * transformData.objectToWorld;

    // Some games pass invalid matrices which D3D9 apparently doesnt care about.
    // since we'll be doing inversions and other matrix operations, we need to 
    // sanitize those or there be nans.
    transformData.sanitize();

    if (m_flags.test(D3D9RtxFlag::DirtyClipPlanes)) {
      m_flags.clr(D3D9RtxFlag::DirtyClipPlanes);

      // Find one truly enabled clip plane because we don't support more than one
      transformData.enableClipPlane = false;
      if (d3d9State().renderStates[D3DRS_CLIPPLANEENABLE] != 0) {
        for (int i = 0; i < caps::MaxClipPlanes; ++i) {
          // Check the enable bit
          if ((d3d9State().renderStates[D3DRS_CLIPPLANEENABLE] & (1 << i)) == 0)
            continue;

          // Make sure that the plane equation is not degenerate
          const Vector4 plane = Vector4(d3d9State().clipPlanes[i].coeff);
          if (lengthSqr(plane.xyz()) > 0.f) {
            if (transformData.enableClipPlane) {
              ONCE(Logger::info(str::format("[RTX-Compatibility-Info] Using more than 1 user clip plane is not supported.")));
              break;
            }

            transformData.enableClipPlane = true;
            transformData.clipPlane = plane;
          }
        }
      }
    }

    if (m_flags.test(D3D9RtxFlag::DirtyLights)) {
      m_flags.clr(D3D9RtxFlag::DirtyLights);

      std::vector<D3DLIGHT9> activeLightsRT;
      uint32_t lightIdx = 0;
      for (auto idx : d3d9State().enabledLightIndices) {
        if (idx == UINT32_MAX)
          continue;
        activeLightsRT.push_back(d3d9State().lights[idx].value());
      }

      {
        static uint64_t sLightLogCounter = 0;
        sLightLogCounter++;
        if (sLightLogCounter <= 30) {
          Logger::info(str::format("[RTX-LightCount-Log] call=", sLightLogCounter, " activeLights=", activeLightsRT.size()));
        }
      }
      m_parent->EmitCs([activeLightsRT, lightIdx](DxvkContext* ctx) {
          static_cast<RtxContext*>(ctx)->addLights(activeLightsRT.data(), activeLightsRT.size());
        });
    }

    // Stencil state is important to Remix
    m_activeDrawCallState.stencilEnabled = d3d9State().renderStates[D3DRS_STENCILENABLE];

    // Process textures
    if (m_parent->UseProgrammablePS()) {
      return processTextures<false>();
    } else {
      return processTextures<true>();
    }
  }

  D3D9Rtx::DrawCallType D3D9Rtx::makeDrawCallType(const DrawContext& drawContext) {
    // Track the drawcall index so we can use it in rtx_context
    m_activeDrawCallState.drawCallID = m_drawCallID++;
    m_activeDrawCallState.isDrawingToRaytracedRenderTarget = false;
    m_activeDrawCallState.isUsingRaytracedRenderTarget = false;

    if (m_drawCallID < (uint32_t)RtxOptions::drawCallRange().x ||
        m_drawCallID > (uint32_t)RtxOptions::drawCallRange().y) {
      return { RtxGeometryStatus::Ignored, false };
    }

    // Raytraced Render Target Support
    // If the bound texture for this draw call is one that has been used as a render target then store its id
    if (RtxOptions::RaytracedRenderTarget::enable()) {
      for (uint32_t i : bit::BitMask(m_parent->GetActiveRTTextures())) {
        D3D9CommonTexture* texture = GetCommonTexture(d3d9State().textures[i]);
        if (lookupHash(RtxOptions::raytracedRenderTargetTextures(), texture->GetImage()->getDescriptorHash())) {
          m_activeDrawCallState.isUsingRaytracedRenderTarget = true;
        }
      }
    }

    if (m_parent->UseProgrammableVS() && !useVertexCapture()) {
      ONCE(Logger::info("[RTX-Compatibility-Info] Skipping draw call with shader usage as vertex capture is not enabled."));
      return { RtxGeometryStatus::Ignored, false };
    }

    // rtx.ignorePixelShaderNames: drop draws by pixel shader. AquaMark3's water surface shares its
    // caustic texture with every structure, so it can't be ignored by texture hash; it is the only
    // draw using its ps_1_4 shader.
    if (d3d9State().pixelShader.ptr() != nullptr) {
      static const std::vector<std::string> ignoredPsPrefixes = []() {
        std::vector<std::string> prefixes;
        std::stringstream ss(ignorePixelShaderNames());
        std::string token;
        while (std::getline(ss, token, ',')) {
          if (!token.empty()) {
            prefixes.push_back(token);
          }
        }
        return prefixes;
      }();
      if (!ignoredPsPrefixes.empty()) {
        const std::string psName = d3d9State().pixelShader->GetCommonShader()->GetName();
        for (const auto& prefix : ignoredPsPrefixes) {
          if (psName.compare(0, prefix.size(), prefix) == 0) {
            ONCE(Logger::info(str::format("[RTX-IgnorePS] ignoring draws with pixel shader ", psName)));
            return { RtxGeometryStatus::Ignored, false };
          }
        }
      }
    }

    if (drawContext.PrimitiveCount == 0) {
      ONCE(Logger::info("[RTX-Compatibility-Info] Skipped invalid drawcall, primitive count was 0."));
      return { RtxGeometryStatus::Ignored, false };
    }

    // Only certain draw calls are worth raytracing
    if (!isPrimitiveSupported(drawContext.PrimitiveType)) {
      ONCE(Logger::info(str::format("[RTX-Compatibility-Info] Trying to raytrace an unsupported primitive topology [", drawContext.PrimitiveType, "]. Ignoring.")));
      return { RtxGeometryStatus::Ignored, false };
    }

    if (!RtxOptions::enableAlphaTest() && m_parent->IsAlphaTestEnabled()) {
      ONCE(Logger::info(str::format("[RTX-Compatibility-Info] Raytracing an alpha-tested draw call when alpha-tested objects disabled in RT. Ignoring.")));
      return { RtxGeometryStatus::Ignored, false };
    }

    if (!RtxOptions::enableAlphaBlend() && d3d9State().renderStates[D3DRS_ALPHABLENDENABLE]) {
      ONCE(Logger::info(str::format("[RTX-Compatibility-Info] Raytracing an alpha-blended draw call when alpha-blended objects disabled in RT. Ignoring.")));
      return { RtxGeometryStatus::Ignored, false };
    }
    
    {
      static const std::vector<std::string> sHide = []() {
        std::vector<std::string> v;
        std::stringstream ss(RtxOptions::hideTestShaders());
        std::string token;
        while (std::getline(ss, token, ',')) {
          if (!token.empty()) {
            v.push_back(token);
          }
        }
        return v;
      }();
      const uint64_t frame = GetReflexFrameId();
      if (!sHide.empty() && m_parent->UseProgrammableVS() && d3d9State().vertexShader.ptr() != nullptr && frame >= RtxOptions::hideTestStart()) {
        const uint64_t k = (frame - RtxOptions::hideTestStart()) / std::max(RtxOptions::hideTestLength(), 1u);
        if (k < sHide.size()) {
          static uint64_t sLast = ~0ull;
          if (sLast != k) {
            sLast = k;
            Logger::info(str::format("[RTX-HideTest] f=", frame, " hiding ", sHide[k]));
          }
          const std::string vs = d3d9State().vertexShader->GetCommonShader()->GetName();
          const bool isTerrain = vs.compare(0, 11, "VS_3daab3ef") == 0;
          // The HUD is drawn without depth test; keep it, it carries the frame counter
          if (!isTerrain && d3d9State().renderStates[D3DRS_ZENABLE] != D3DZB_FALSE && (sHide[k] == "ALL" || vs.compare(0, sHide[k].size(), sHide[k]) == 0)) {
            return { RtxGeometryStatus::Ignored, false };
          }
        }
      }
    }

    if (RtxOptions::skipNoEffectDraws()) {
      const auto& rs = d3d9State().renderStates;
      const bool noBlendEffect = rs[D3DRS_ALPHABLENDENABLE] && rs[D3DRS_SRCBLEND] == D3DBLEND_ZERO && rs[D3DRS_DESTBLEND] == D3DBLEND_ONE;
      const bool neverPasses = (rs[D3DRS_ZENABLE] && rs[D3DRS_ZFUNC] == D3DCMP_NEVER) || (rs[D3DRS_ALPHATESTENABLE] && rs[D3DRS_ALPHAFUNC] == D3DCMP_NEVER);
      if (noBlendEffect || neverPasses) {
        static uint32_t sSkipped = 0;
        if (sSkipped++ < 50) {
          Logger::info(str::format("[RTX-NoEffect] f=", GetReflexFrameId(), " blend=", noBlendEffect, " never=", neverPasses, " prims=", drawContext.PrimitiveCount));
        }
        return { RtxGeometryStatus::Ignored, false };
      }
    }

      // Session 14 (AquaMark3): the game's bubbles (rtx.bubbles.*) become ray-traced spheres in the composite pass instead of flat sprites;
      // as unordered particles their light joined the surface behind them and the mist of that distance hid them.
      if (RtxBubbles::enable() && m_parent->UseProgrammableVS() && d3d9State().vertexShader.ptr() != nullptr &&
          d3d9State().renderStates[D3DRS_ALPHABLENDENABLE] && d3d9State().textures[0] != nullptr &&
          d3d9State().vertexShader->GetCommonShader()->GetName().compare(0, 11, "VS_bd19d3ae") == 0) {
        D3D9CommonTexture* bubbleTexture = GetCommonTexture(d3d9State().textures[0]);
        if (bubbleTexture != nullptr && bubbleTexture->GetImage() != nullptr &&
            lookupHash(RtxBubbles::textures(), bubbleTexture->GetImage()->getHash())) {
          const auto& fc = d3d9State().vsConsts.fConsts;
          const uint32_t count = std::min(drawContext.PrimitiveCount / 2, 119u);
          const uint64_t frame = GetReflexFrameId();
          for (uint32_t i = 0; i < count; i++) {
            const Vector4& p = fc[16 + 2 * i];
            const Vector4& q = fc[17 + 2 * i];
            BubbleParticle bubble;
            bubble.x = p.x;
            bubble.y = p.y;
            bubble.z = p.z;
            bubble.radius = q.z * RtxBubbles::sizeScale();
            bubble.alpha = std::clamp(2.f * (q.y - std::floor(q.y)), 0.f, 1.f);
            RtxBubbles::submit(frame, bubble);
          }
          if (RtxBubbles::hideGameBubbles()) {
            return { RtxGeometryStatus::Ignored, false };
          }
        }
      }

    // Session 14 (AquaMark3): the game's smoke and fire particles start NVIDIA Flow smoke (rtx.flow.*). VS_bd19d3ae is instanced:
    // particle i has position c16[2i].xyz and size c17[2i].z; c17.y packs blue (integer part / 512) and alpha (2 x fraction).
    if (RtxFlow::enable() && m_parent->UseProgrammableVS() && d3d9State().vertexShader.ptr() != nullptr &&
        d3d9State().renderStates[D3DRS_ALPHABLENDENABLE]) {
      const auto& rs = d3d9State().renderStates;
      const bool fire = rs[D3DRS_DESTBLEND] == D3DBLEND_ONE;
      const bool smoke = rs[D3DRS_SRCBLEND] == D3DBLEND_SRCALPHA && rs[D3DRS_DESTBLEND] == D3DBLEND_INVSRCALPHA;
      if ((fire || smoke) && d3d9State().vertexShader->GetCommonShader()->GetName().compare(0, 11, "VS_bd19d3ae") == 0) {
        const auto& fc = d3d9State().vsConsts.fConsts;
        const uint32_t count = std::min(drawContext.PrimitiveCount / 2, 119u);
        const uint64_t frame = GetReflexFrameId();
        if (RtxFlow::gameEmitters()) {
          for (uint32_t i = 0; i < count; i++) {
            const Vector4& p = fc[16 + 2 * i];
            const Vector4& q = fc[17 + 2 * i];
            FlowParticle particle;
            particle.x = p.x;
            particle.y = p.y;
            particle.z = p.z;
            particle.size = q.z;
            particle.alpha = std::clamp(2.f * (q.y - std::floor(q.y)), 0.f, 1.f);
            particle.fire = fire ? 1u : 0u;
            RtxFlow::get().submitParticle(frame, particle);
          }
        }
        // Session 14 (AquaMark3): in the scenes with thick grey clouds the game's own smoke is drawn on top of Flow (rtx.flow.showGameSmokeFrames)
        static std::string sShowRangesText;
        static std::vector<std::pair<uint64_t, uint64_t>> sShowRanges;
        if (sShowRangesText != RtxFlow::showGameSmokeFrames()) {
          sShowRangesText = RtxFlow::showGameSmokeFrames();
          sShowRanges.clear();
          std::stringstream ranges(sShowRangesText);
          std::string item;
          while (std::getline(ranges, item, ',')) {
            const size_t dash = item.find('-');
            try {
              const uint64_t a = std::stoull(item.substr(0, dash));
              const uint64_t b = dash == std::string::npos ? a : std::stoull(item.substr(dash + 1));
              sShowRanges.emplace_back(a, b);
            } catch (...) {
            }
          }
        }
        bool showGameSmoke = false;
        for (const auto& range : sShowRanges) {
          showGameSmoke |= frame >= range.first && frame <= range.second;
        }
        if (smoke && RtxFlow::hideGameSmoke() && !showGameSmoke) {
          return { RtxGeometryStatus::Ignored, false };
        }
        if (fire && RtxFlow::fireEnable() && RtxFlow::hideGameFire()) {
          return { RtxGeometryStatus::Ignored, false };
        }
      }
    }

    if (RtxOptions::skipInvisibleSprites() && m_parent->UseProgrammableVS() && d3d9State().vertexShader.ptr() != nullptr) {
      const auto& fc = d3d9State().vsConsts.fConsts;
      // oD0 = c7 * vertex colour + c6
      if (fc[7].w < 0.004f && fc[6].w < 0.004f && d3d9State().renderStates[D3DRS_ALPHABLENDENABLE] && d3d9State().renderStates[D3DRS_DESTBLEND] == D3DBLEND_ONE) {
        const D3D9CommonShader* shader = d3d9State().vertexShader->GetCommonShader();
        static std::unordered_map<const D3D9CommonShader*, bool> sIsGlowShader;
        auto it = sIsGlowShader.find(shader);
        if (it == sIsGlowShader.end()) {
          bool match = false;
          const std::string vsName = shader->GetName();
          std::stringstream ss(spritePullShaderNames());
          std::string token;
          while (std::getline(ss, token, ',')) {
            match |= !token.empty() && vsName.compare(0, token.size(), token) == 0;
          }
          it = sIsGlowShader.emplace(shader, match).first;
        }
        if (it->second) {
          ONCE(Logger::info("[RTX-Compatibility-Info] Skipping invisible glow sprites (rtx.skipInvisibleSprites)."));
          return { RtxGeometryStatus::Ignored, false };
        }
      }
    }

    if (m_activeOcclusionQueries > 0) {
      ONCE(Logger::info(str::format("[RTX-Compatibility-Info] Trying to raytrace an occlusion query. Ignoring.")));
      return { RtxGeometryStatus::Rasterized, false };
    }

    if (d3d9State().renderTargets[kRenderTargetIndex] == nullptr) {
      ONCE(Logger::info("[RTX-Compatibility-Info] Skipped drawcall, as no color render target bound."));
      return { RtxGeometryStatus::Ignored, false };
    }

    {
      D3D9CommonTexture* rtTexture = GetCommonTexture(d3d9State().renderTargets[kRenderTargetIndex]->GetBaseTexture());
      if (rtTexture != nullptr && rtTexture->GetImage() == nullptr) {
        ONCE(Logger::info("[RTX-Compatibility-Info] Skipped drawcall, render target has no GPU image (possibly a depth-only pass)."));
        return { RtxGeometryStatus::Ignored, false };
      }
    }

    constexpr DWORD rgbWriteMask = D3DCOLORWRITEENABLE_RED | D3DCOLORWRITEENABLE_GREEN | D3DCOLORWRITEENABLE_BLUE;
    if ((d3d9State().renderStates[ColorWriteIndex(kRenderTargetIndex)] & rgbWriteMask) != rgbWriteMask) {
      ONCE(Logger::info("[RTX-Compatibility-Info] Skipped drawcall, colour write disabled."));
      return { RtxGeometryStatus::Ignored, false };
    }

    // Ensure present parameters for the swapchain have been cached
    // Note: This assumes that ResetSwapChain has been called at some point before this call, typically done after creating a swapchain.
    assert(m_activePresentParams.has_value());

    // Attempt to detect shadow mask draws and ignore them
    // Conditions: non-textured flood-fill draws into a small quad render target
    if (((d3d9State().textureStages[0][D3DTSS_COLOROP] == D3DTOP_SELECTARG1 && d3d9State().textureStages[0][D3DTSS_COLORARG1] != D3DTA_TEXTURE) ||
         (d3d9State().textureStages[0][D3DTSS_COLOROP] == D3DTOP_SELECTARG2 && d3d9State().textureStages[0][D3DTSS_COLORARG2] != D3DTA_TEXTURE))) {
      const auto& rtExt = d3d9State().renderTargets[kRenderTargetIndex]->GetSurfaceExtent();
      // If rt is a quad at least 4 times smaller than backbuffer and the format is invalid format, then it is likely a shadow mask
      if (rtExt.width == rtExt.height && rtExt.width < m_activePresentParams->BackBufferWidth / 4 &&
          Resources::getFormatCompatibilityCategory(d3d9State().renderTargets[kRenderTargetIndex]->GetImageView(false)->imageInfo().format) == RtxTextureFormatCompatibilityCategory::InvalidFormatCompatibilityCategory) {
        ONCE(Logger::info("[RTX-Compatibility-Info] Skipped shadow mask drawcall."));
        return { RtxGeometryStatus::Ignored, false };
      }
    }

    // Raytraced Render Target
    // If this isn't the primary render target but we have used this render target before then 
    // store the current camera matrices in case this render target is intended to be used as 
    // a texture for some geometry later
    if (RtxOptions::RaytracedRenderTarget::enable()) {
      D3D9CommonTexture* texture = GetCommonTexture(d3d9State().renderTargets[kRenderTargetIndex]->GetBaseTexture());
      if (texture && texture->GetImage() != nullptr && lookupHash(RtxOptions::raytracedRenderTargetTextures(), texture->GetImage()->getDescriptorHash())) {
        m_activeDrawCallState.isDrawingToRaytracedRenderTarget = true;
        return { RtxGeometryStatus::RayTraced, false };
      }
    }

    if (!s_isDxvkResolutionEnvVarSet) {
      // NOTE: This can fail when setting DXVK_RESOLUTION_WIDTH or HEIGHT
      const bool isPrimary = isRenderTargetPrimary(*m_activePresentParams, d3d9State().renderTargets[kRenderTargetIndex]->GetCommonTexture()->Desc());

      if (!isPrimary) {
        ONCE(Logger::info("[RTX-Compatibility-Info] Found a draw call to a non-primary, non-raytraced render target. Falling back to rasterization"));
        return { RtxGeometryStatus::Rasterized, false };
      }
    }

    // Detect stencil shadow draws and ignore them
    // Conditions: passingthrough stencil is enabled with increment or decrement z-fail action
    if (d3d9State().renderStates[D3DRS_STENCILENABLE] == TRUE &&
        d3d9State().renderStates[D3DRS_STENCILFUNC] == D3DCMP_ALWAYS &&
        (d3d9State().renderStates[D3DRS_STENCILZFAIL] == D3DSTENCILOP_DECR || d3d9State().renderStates[D3DRS_STENCILZFAIL] == D3DSTENCILOP_INCR ||
         d3d9State().renderStates[D3DRS_STENCILZFAIL] == D3DSTENCILOP_DECRSAT || d3d9State().renderStates[D3DRS_STENCILZFAIL] == D3DSTENCILOP_INCRSAT) &&
        d3d9State().renderStates[D3DRS_ZWRITEENABLE] == FALSE) {
      ONCE(Logger::info("[RTX-Compatibility-Info] Skipped stencil shadow drawcall."));
      return { RtxGeometryStatus::Ignored, false };
    }

    // Check UI only to the primary render target
    if (isRenderingUI()) {
      return {
        RtxGeometryStatus::Rasterized,
        true, // UI rendering detected => trigger RTX injection
      };
    }

    // TODO(REMIX-760): Support reverse engineering pre-transformed vertices
    if (d3d9State().vertexDecl != nullptr) {
      if (d3d9State().vertexDecl->TestFlag(D3D9VertexDeclFlag::HasPositionT)) {
        if (preTransformedVerticesIsUI()) {
          return { RtxGeometryStatus::Rasterized, true };
        } else {
          ONCE(Logger::info("[RTX-Compatibility-Info] Skipped drawcall, using pre-transformed vertices which isn't currently supported."));
          return { RtxGeometryStatus::Rasterized, false };
        }
      }
    }

    return { RtxGeometryStatus::RayTraced, false };
  }

  bool D3D9Rtx::checkBoundTextureCategory(const fast_unordered_set& textureCategory) const {
    const uint32_t usedSamplerMask = m_parent->m_psShaderMasks.samplerMask | m_parent->m_vsShaderMasks.samplerMask;
    const uint32_t usedTextureMask = m_parent->m_activeTextures & usedSamplerMask;
    for (uint32_t idx : bit::BitMask(usedTextureMask)) {
      if (!d3d9State().textures[idx]) {
        continue;
      }

      auto texture = GetCommonTexture(d3d9State().textures[idx]);

      const XXH64_hash_t texHash = texture->GetSampleView(false)->image()->getHash();
      if (textureCategory.find(texHash) != textureCategory.end()) {
        return true;
      }
    }

    return false;
  }

  bool D3D9Rtx::isRenderingUI() {
    if (!m_parent->UseProgrammableVS() && orthographicIsUI()) {
      // Here we assume drawcalls with an orthographic projection are UI calls (as this pattern is common, and we can't raytrace these objects).
      const bool isOrthographic = (d3d9State().transforms[GetTransformIndex(D3DTS_PROJECTION)][3][3] == 1.0f);
      const bool zWriteEnabled = d3d9State().renderStates[D3DRS_ZWRITEENABLE];
      if (isOrthographic && !zWriteEnabled) {
        return true;
      }
    }

    // AquaMark3: the HUD (logo, FPS/frame counter, chapter titles) is drawn as many small,
    // per-frame-regenerated texture tiles through a programmable "m4x4 oPos, v0, c2" vertex
    // shader, so neither the fixed-function orthographic check above nor rtx.uiTextures can
    // catch it. Its matrix is orthographic: the row producing clip-space w is (0, 0, 0, 1),
    // whereas 3D draws through the same shader pattern carry a perspective row.
    const int32_t uiWvpIdx = uiOrthoWvpConstantIndex();
    if (uiWvpIdx >= 0 && m_parent->UseProgrammableVS() && d3d9State().vertexShader.ptr() != nullptr) {
      static const std::vector<std::string> uiShaderPrefixes = []() {
        std::vector<std::string> prefixes;
        std::stringstream ss(uiVertexShaderNames());
        std::string token;
        while (std::getline(ss, token, ',')) {
          if (!token.empty()) {
            prefixes.push_back(token);
          }
        }
        return prefixes;
      }();
      const std::string vsName = d3d9State().vertexShader->GetCommonShader()->GetName();
      bool nameMatches = false;
      for (const auto& prefix : uiShaderPrefixes) {
        if (vsName.compare(0, prefix.size(), prefix) == 0) {
          nameMatches = true;
          break;
        }
      }
      const auto& fc = d3d9State().vsConsts.fConsts;
      constexpr int32_t kFConstCount = sizeof(fc) / sizeof(fc[0]);
      if (nameMatches && uiWvpIdx + 3 < kFConstCount) {
        // AquaMark3's 2D matrix has w = 10*z + 10000 (not the textbook (0,0,0,1)), so "flat" is
        // tested as: w independent of x and y, plus depth testing off (the HUD never z-tests,
        // 3D geometry does).
        const auto& wRow = fc[uiWvpIdx + 3];
        constexpr float kEps = 1e-5f;
        const bool zTestOff = d3d9State().renderStates[D3DRS_ZENABLE] == D3DZB_FALSE;
        const bool flatW = std::abs(wRow.x) < kEps && std::abs(wRow.y) < kEps;
        const bool isUi = zTestOff && flatW;
        static uint32_t sLogCount[2] = { 0, 0 };
        static uint64_t sSeen[2] = { 0, 0 };
        sSeen[isUi ? 1 : 0]++;
        if (sLogCount[isUi ? 1 : 0] < 20 || (sSeen[isUi ? 1 : 0] % 20000) == 0) {
          sLogCount[isUi ? 1 : 0]++;
          Logger::info(str::format("[RTX-UiOrtho] vs=", vsName, " wRow=(", wRow.x, ",", wRow.y, ",", wRow.z, ",", wRow.w, ") ui=", isUi ? 1 : 0,
                                   " zwrite=", d3d9State().renderStates[D3DRS_ZWRITEENABLE], " zenable=", d3d9State().renderStates[D3DRS_ZENABLE],
                                   " seen=", sSeen[isUi ? 1 : 0]));
        }
        if (isUi) {
          return true;
        }
      }
    }

    // Check if UI texture bound
    return checkBoundTextureCategory(RtxOptions::uiTextures());
  }

  PrepareDrawFlags D3D9Rtx::internalPrepareDraw(const IndexContext& indexContext, const VertexContext vertexContext[caps::MaxStreams], const DrawContext& drawContext) {
    ScopedCpuProfileZone();
    m_staticTerrainPending = false;

    // RTX was injected => treat everything else as rasterized,
    // unless this draw targets a raytraced render target (e.g. render-to-texture
    // in games that draw UI before 3D content).
    if (m_rtxInjectTriggered) {
      bool isRaytracedRenderTarget = false;
      if (RtxOptions::RaytracedRenderTarget::enable()) {
        D3D9CommonTexture* texture = GetCommonTexture(d3d9State().renderTargets[kRenderTargetIndex]->GetBaseTexture());
        if (texture && texture->GetImage() != nullptr && lookupHash(RtxOptions::raytracedRenderTargetTextures(), texture->GetImage()->getDescriptorHash())) {
          isRaytracedRenderTarget = true;
        }
      }
      if (!isRaytracedRenderTarget) {
        return RtxOptions::skipDrawCallsPostRTXInjection()
               ? PrepareDrawFlag::Ignore
               : PrepareDrawFlag::PreserveDrawCallAndItsState;
      }
    }

    const auto [status, triggerRtxInjection] = makeDrawCallType(drawContext);

    // When raytracing is enabled we want to completely remove the ignored drawcalls from further processing as early as possible
    const PrepareDrawFlags prepareFlagsForIgnoredDraws = RtxOptions::enableRaytracing()
                                                         ? PrepareDrawFlag::Ignore
                                                         : PrepareDrawFlag::PreserveDrawCallAndItsState;

    if (status == RtxGeometryStatus::Ignored) {
      return prepareFlagsForIgnoredDraws;
    }

    if (triggerRtxInjection) {
      // Bind all resources required for this drawcall to context first (i.e. render targets)
      m_parent->PrepareDraw(drawContext.PrimitiveType);

      triggerInjectRTX();

      m_rtxInjectTriggered = true;
      return PrepareDrawFlag::PreserveDrawCallAndItsState;
    }

    if (status == RtxGeometryStatus::Rasterized) {
      return PrepareDrawFlag::PreserveDrawCallAndItsState;
    }

    m_forceGeometryCopy = RtxOptions::useBuffersDirectly() == false;
    m_forceGeometryCopy |= m_parent->GetOptions()->allowDiscard == false;

    // The packet we'll send to RtxContext with information about geometry
    RasterGeometry& geoData = m_activeDrawCallState.geometryData;
    geoData = {};
    geoData.cullMode = DecodeCullMode(D3DCULL(d3d9State().renderStates[D3DRS_CULLMODE]));
    geoData.frontFace = VK_FRONT_FACE_CLOCKWISE;
    geoData.topology = DecodeInputAssemblyState(drawContext.PrimitiveType).primitiveTopology;

    // This can be negative!!
    int vertexIndexOffset = drawContext.BaseVertexIndex;

    // Process index buffer
    uint32_t minIndex = 0, maxIndex = 0;
    if (indexContext.indexType != VK_INDEX_TYPE_NONE_KHR) {
      geoData.indexCount = GetVertexCount(drawContext.PrimitiveType, drawContext.PrimitiveCount);

      if (indexContext.indexType == VK_INDEX_TYPE_UINT16)
        geoData.indexBuffer = RasterBuffer(processIndexBuffer<uint16_t>(geoData.indexCount, drawContext.StartIndex, indexContext, minIndex, maxIndex), 0, 2, indexContext.indexType);
      else
        geoData.indexBuffer = RasterBuffer(processIndexBuffer<uint32_t>(geoData.indexCount, drawContext.StartIndex, indexContext, minIndex, maxIndex), 0, 4, indexContext.indexType);

      // Unlikely, but invalid
      if (maxIndex == minIndex) {
        ONCE(Logger::info("[RTX-Compatibility-Info] Skipped invalid drawcall, no triangles detected in index buffer."));
        return prepareFlagsForIgnoredDraws;
      }

      geoData.vertexCount = maxIndex - minIndex + 1;
      vertexIndexOffset += minIndex;
    } else {
      geoData.vertexCount = GetVertexCount(drawContext.PrimitiveType, drawContext.PrimitiveCount);
    }

    if (geoData.vertexCount == 0) {
      ONCE(Logger::info("[RTX-Compatibility-Info] Skipped invalid drawcall, no vertices detected."));
      return prepareFlagsForIgnoredDraws;
    }

    if (RtxOptions::RaytracedRenderTarget::enable()) {
      // If this draw call has an RT texture bound
      if (m_activeDrawCallState.isUsingRaytracedRenderTarget) {
        // We validate this state below
        m_activeDrawCallState.isUsingRaytracedRenderTarget = false;
        // Try and find the has of the positions
        for (uint32_t i : bit::BitMask(m_parent->GetActiveRTTextures())) {
          D3D9CommonTexture* texture = GetCommonTexture(d3d9State().textures[i]);
          auto hash = texture->GetImage()->getDescriptorHash();
          if (lookupHash(RtxOptions::raytracedRenderTargetTextures(), hash)) {
            // Mark this as a valid Raytraced Render Target draw call
            m_activeDrawCallState.isUsingRaytracedRenderTarget = true;
          }
        }
      }
    }

    m_activeDrawCallState.categories = 0;
    m_activeDrawCallState.materialData = {};

    // Fetch all the legacy state (colour modes, alpha test, etc...)
    setLegacyMaterialState(m_parent, m_parent->m_alphaSwizzleRTs & (1 << kRenderTargetIndex), m_activeDrawCallState.materialData);

    // Fetch fog state 
    setFogState(m_parent, m_activeDrawCallState.fogState);

    // Fetch all the render state and send it to rtx context (textures, transforms, etc.)
    if (!processRenderState()) {
      return prepareFlagsForIgnoredDraws;
    }

    // Remix does not cull blended draws, and AquaMark3 draws solid objects with blending on (ONE / ZERO)
    if (RtxOptions::nearCullDistance() > 0.f && m_parent->UseProgrammableVS() && geoData.cullMode != VK_CULL_MODE_NONE) {
      const auto& rs = d3d9State().renderStates;
      const auto& fc = d3d9State().vsConsts.fConsts; // fused WVP in c3..c6: the w column is the object origin in view space
      const float x = fc[3].w, y = fc[4].w, z = fc[6].w;
      if (rs[D3DRS_ALPHABLENDENABLE] && rs[D3DRS_SRCBLEND] == D3DBLEND_ONE && rs[D3DRS_DESTBLEND] == D3DBLEND_ZERO &&
          x * x + z * z < RtxOptions::nearCullDistance() * RtxOptions::nearCullDistance() && std::abs(y) < 150.f) {
        geoData.forceCullBit = true;
        static uint32_t sNearCull = 0;
        if (sNearCull++ < 400) {
          Logger::info(str::format("[RTX-NearCull] f=", GetReflexFrameId(), " view=", x, ",", y, ",", z, " verts=", geoData.vertexCount, " cull=", rs[D3DRS_CULLMODE]));
        }
      }
    }

    // Max offseted index value within a buffer slice that geoData contains
    const uint32_t maxOffsetedIndex = maxIndex - minIndex;

    // Copy all the vertices into a staging buffer.  Assign fields of the geoData structure.
    processVertices(vertexContext, vertexIndexOffset, geoData);
    filterStaticTerrain(vertexContext, vertexIndexOffset, geoData);
    geoData.futureGeometryHashes = computeHash(geoData, maxOffsetedIndex);
    geoData.futureBoundingBox = computeAxisAlignedBoundingBox(geoData);
    
    // Process skinning data
    m_activeDrawCallState.futureSkinningData = processSkinning(geoData);

    // Hash material data
    m_activeDrawCallState.materialData.updateCachedHash();
    {
      static std::unordered_set<XXH64_hash_t> sLoggedMaterials;
      const XXH64_hash_t matHash = m_activeDrawCallState.materialData.getHash();
      // Session 9: log once per (material, vertex shader, pixel shader), not once per material: a
      // material hash (= albedo texture) first seen on the water hid every later draw that also
      // ended up with the caustic texture as albedo.
      const void* shaderPtrs[2] = { d3d9State().vertexShader.ptr(), d3d9State().pixelShader.ptr() };
      const XXH64_hash_t logKey = XXH64(shaderPtrs, sizeof(shaderPtrs), matHash);
      if (sLoggedMaterials.size() < 4096 && sLoggedMaterials.insert(logKey).second) {
        std::string vsName = "none", psName = "none";
        if (d3d9State().vertexShader.ptr() != nullptr) vsName = d3d9State().vertexShader->GetCommonShader()->GetName();
        if (d3d9State().pixelShader.ptr() != nullptr) psName = d3d9State().pixelShader->GetCommonShader()->GetName();
        std::string bound;
        for (uint32_t s = 0; s < 4; s++) {
          XXH64_hash_t h = 0;
          if (d3d9State().textures[s] != nullptr) {
            D3D9CommonTexture* t = GetCommonTexture(d3d9State().textures[s]);
            if (t != nullptr && t->GetImage() != nullptr) h = t->GetImage()->getHash();
          }
          bound += str::format(" s", s, "=0x", std::hex, h, std::dec);
        }
        Logger::info(str::format("[RTX-MatTex] material=0x", std::hex, matHash,
          " tex0=0x", m_activeDrawCallState.materialData.colorTextures[0].getImageHash(),
          " tex1=0x", m_activeDrawCallState.materialData.colorTextures[1].getImageHash(), std::dec,
          bound, " vs=", vsName, " ps=", psName,
          " blend=", d3d9State().renderStates[D3DRS_ALPHABLENDENABLE], " src=", d3d9State().renderStates[D3DRS_SRCBLEND], " dst=", d3d9State().renderStates[D3DRS_DESTBLEND],
          " verts=", geoData.vertexCount, " idx=", geoData.indexCount));
        // Session 8: texture-stage combiner setup, to see which stage really provides the base
        // colour (COLOROP/ARG1/ARG2 and ALPHAOP/ARG1/ARG2 per stage, raw D3D enum values).
        std::string tss;
        for (uint32_t s = 0; s < 4; s++) {
          const auto& ts = d3d9State().textureStages[s];
          tss += str::format(" t", s, "=c", ts[DXVK_TSS_COLOROP], ":", ts[DXVK_TSS_COLORARG1], ",", ts[DXVK_TSS_COLORARG2],
                             "/a", ts[DXVK_TSS_ALPHAOP], ":", ts[DXVK_TSS_ALPHAARG1], ",", ts[DXVK_TSS_ALPHAARG2],
                             "/i", ts[DXVK_TSS_TEXCOORDINDEX]);
        }
        Logger::info(str::format("[RTX-MatTSS] material=0x", std::hex, matHash, std::dec, tss,
                                 " tfactor=0x", std::hex, d3d9State().renderStates[D3DRS_TEXTUREFACTOR], std::dec,
                                 " atest=", d3d9State().renderStates[D3DRS_ALPHATESTENABLE],
                                 " afunc=", d3d9State().renderStates[D3DRS_ALPHAFUNC],
                                 " aref=", d3d9State().renderStates[D3DRS_ALPHAREF],
                                 " zwrite=", d3d9State().renderStates[D3DRS_ZWRITEENABLE]));
      }
    }
    {
      static const std::vector<std::pair<uint64_t, uint64_t>> sRanges = []() {
        std::vector<std::pair<uint64_t, uint64_t>> r;
        std::stringstream ss(RtxOptions::drawLogFrames());
        std::string token;
        while (std::getline(ss, token, ',')) {
          const size_t dash = token.find('-');
          if (dash != std::string::npos) {
            r.emplace_back(std::strtoull(token.c_str(), nullptr, 10), std::strtoull(token.c_str() + dash + 1, nullptr, 10));
          }
        }
        return r;
      }();
      const uint64_t frame = GetReflexFrameId();
      for (const auto& range : sRanges) {
        if (frame < range.first || frame > range.second) {
          continue;
        }
        const auto& rs = d3d9State().renderStates;
        const auto& fc = d3d9State().vsConsts.fConsts;
        const bool vs = m_parent->UseProgrammableVS() && d3d9State().vertexShader.ptr() != nullptr;
        std::string tex;
        for (uint32_t s = 0; s < 3; s++) {
          D3D9CommonTexture* t = d3d9State().textures[s] != nullptr ? GetCommonTexture(d3d9State().textures[s]) : nullptr;
          tex += str::format(s ? "," : "", std::hex, t != nullptr && t->GetImage() != nullptr ? uint32_t(t->GetImage()->getHash() >> 32) : 0u, std::dec);
        }
        Logger::info(str::format("[RTX-Draw] f=", frame, " vs=", vs ? d3d9State().vertexShader->GetCommonShader()->GetName().substr(0, 11) : "none",
          " ps=", d3d9State().pixelShader.ptr() != nullptr ? d3d9State().pixelShader->GetCommonShader()->GetName().substr(0, 11) : "none",
          " tex=", tex, " v=", geoData.vertexCount, " i=", geoData.indexCount,
          " b=", rs[D3DRS_ALPHABLENDENABLE], ":", rs[D3DRS_SRCBLEND], ":", rs[D3DRS_DESTBLEND], " z=", rs[D3DRS_ZENABLE], ":", rs[D3DRS_ZFUNC], ":", rs[D3DRS_ZWRITEENABLE],
          " at=", rs[D3DRS_ALPHATESTENABLE], ":", rs[D3DRS_ALPHAFUNC], ":", rs[D3DRS_ALPHAREF], " cull=", rs[D3DRS_CULLMODE], " st=", rs[D3DRS_STENCILENABLE],
          " c2=", fc[2].w, ",", fc[3].w, ",", fc[4].w, ",", fc[5].w, ",", fc[6].w, " c7=", fc[7].x, ",", fc[7].y, ",", fc[7].z, ",", fc[7].w));
        // Full input of the tall light shaft quads, and the size of every other object (to find what casts a shadow)
        if (vs) {
          const VertexContext& vc0 = vertexContext[0];
          if (vc0.mappedSlice.handle != VK_NULL_HANDLE && vc0.mappedSlice.mapPtr != nullptr && vc0.stride >= 12) {
            const uint8_t* base0 = reinterpret_cast<const uint8_t*>(vc0.mappedSlice.mapPtr) + vc0.offset + int64_t(vc0.stride) * vertexIndexOffset;
            float lo[3] = { 1e30f, 1e30f, 1e30f }, hi[3] = { -1e30f, -1e30f, -1e30f };
            for (uint32_t i = 0; i < geoData.vertexCount; i++) {
              const float* p = reinterpret_cast<const float*>(base0 + size_t(vc0.stride) * i);
              for (uint32_t a = 0; a < 3; a++) { lo[a] = std::min(lo[a], p[a]); hi[a] = std::max(hi[a], p[a]); }
            }
            std::string m;
            for (uint32_t r = 3; r < 7; r++) m += str::format(" [", fc[r].x, ",", fc[r].y, ",", fc[r].z, ",", fc[r].w, "]");
            Logger::info(str::format("[RTX-Box] f=", frame, " ", d3d9State().vertexShader->GetCommonShader()->GetName().substr(0, 11), " tex=", tex, " v=", geoData.vertexCount,
              " lo=", lo[0], ",", lo[1], ",", lo[2], " hi=", hi[0], ",", hi[1], ",", hi[2], " wvp", m));
            if (geoData.vertexCount == 4 && d3d9State().vertexShader->GetCommonShader()->GetName().compare(0, 11, "VS_e8214a9e") == 0) {
              std::string c, v;
              for (uint32_t r = 50; r < 56; r++) c += str::format(" c", r, "=", fc[r].x, ",", fc[r].y, ",", fc[r].z, ",", fc[r].w);
              for (uint32_t i = 0; i < 4; i++) {
                const float* p = reinterpret_cast<const float*>(base0 + size_t(vc0.stride) * i);
                const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
                v += " (";
                for (uint32_t a = 0; a < vc0.stride / 4 && a < 12; a++) v += a == 6 ? str::format(std::hex, u[a], std::dec, ",") : str::format(p[a], ",");
                v += ")";
              }
              Logger::info(str::format("[RTX-Shaft] f=", frame, " stride=", vc0.stride, c, " verts", v));
            }
          }
        }
        if (geoData.vertexCount <= 4 && vs) {
          std::string rows, verts;
          for (uint32_t r = 2; r < 6; r++) {
            rows += str::format(" [", fc[r].x, ",", fc[r].y, ",", fc[r].z, ",", fc[r].w, "]");
          }
          const VertexContext& vc = vertexContext[0];
          if (vc.mappedSlice.handle != VK_NULL_HANDLE && vc.mappedSlice.mapPtr != nullptr && vc.stride >= 12) {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(vc.mappedSlice.mapPtr) + vc.offset + int64_t(vc.stride) * vertexIndexOffset;
            for (uint32_t i = 0; i < geoData.vertexCount; i++) {
              const float* p = reinterpret_cast<const float*>(base + vc.stride * i);
              verts += str::format(" (", p[0], ",", p[1], ",", p[2], ")");
            }
            verts += str::format(" bytes=", std::hex, XXH3_64bits(base, vc.stride * geoData.vertexCount), std::dec);
          }
          Logger::info(str::format("[RTX-Quad] f=", frame, " mat=", std::hex, uint32_t(m_activeDrawCallState.materialData.getHash() >> 32), std::dec,
            " base=", drawContext.BaseVertexIndex, " min=", minIndex, " start=", drawContext.StartIndex, " stride=", vc.stride, " off=", vc.offset, " len=", vc.mappedSlice.length,
            " rows", rows, " verts", verts));
        }
        break;
      }
    }
    if (RtxOptions::spriteLogInterval() > 0 && (m_activeDrawCallState.materialData.getHash() >> 32) == 0x1F79B5DAull && m_parent->UseProgrammableVS()) {
      const auto& fc = d3d9State().vsConsts.fConsts;
      if (fc[5].w > 0.f && fc[5].w < 70.f) {
        Logger::info(str::format("[RTX-Lamp] f=", GetReflexFrameId(), " x=", 960.f + 960.f * fc[2].w / fc[5].w, " y=", 540.f - 540.f * fc[3].w / fc[5].w, " w=", fc[5].w,
          " a=", fc[7].w, " size=", length(Vector3(fc[2].x, fc[2].y, fc[2].z)), " z=", d3d9State().renderStates[D3DRS_ZENABLE], " q=", m_activeOcclusionQueries));
      }
    }
    if (RtxOptions::spriteLogInterval() > 0 && geoData.vertexCount <= 64 && m_parent->UseProgrammableVS() && (GetReflexFrameId() % RtxOptions::spriteLogInterval()) == 0) {
      const auto& fc = d3d9State().vsConsts.fConsts;
      const auto& rs = d3d9State().renderStates;
      const std::string vs = d3d9State().vertexShader->GetCommonShader()->GetName().substr(0, 11);
      const bool batch = vs == "VS_bd19d3ae" || vs == "VS_4d971dab";
      const uint32_t m = (batch || vs == "VS_2adaf102") ? 2 : 3;
      const Vector4 p = batch ? Vector4(fc[16].x, fc[16].y, fc[16].z, 1.f) : Vector4(0.f, 0.f, 0.f, 1.f);
      const float w = dot(fc[m + 3], p);
      Logger::info(str::format("[RTX-Sprite] f=", GetReflexFrameId(), " tex=0x", std::hex, m_activeDrawCallState.materialData.getHash(), std::dec, " ", vs,
        " ps=", d3d9State().pixelShader.ptr() != nullptr ? d3d9State().pixelShader->GetCommonShader()->GetName().substr(0, 11) : std::string("none"),
        " b=", rs[D3DRS_ALPHABLENDENABLE], ":", rs[D3DRS_SRCBLEND], "/", rs[D3DRS_DESTBLEND], "/", rs[D3DRS_BLENDOP], " at=", rs[D3DRS_ALPHATESTENABLE],
        " v=", geoData.vertexCount, " i=", geoData.indexCount, " x=", w > 0.f ? 960.f + 960.f * dot(fc[m], p) / w : -1.f, " y=", w > 0.f ? 540.f - 540.f * dot(fc[m + 1], p) / w : -1.f, " w=", w,
        " c17=", fc[17].x, ",", fc[17].y, ",", fc[17].z,
        " t0=", d3d9State().textureStages[0][DXVK_TSS_COLOROP], "/", d3d9State().textureStages[0][DXVK_TSS_ALPHAOP],
        " t1=", d3d9State().textureStages[1][DXVK_TSS_COLOROP], "/", d3d9State().textureStages[1][DXVK_TSS_ALPHAOP]));
    }
    m_activeDrawCallState.hasEffectLightClipPos = false;
    {
      const int32_t wvpIdx = effectLightWvpConstantIndex();
      if (wvpIdx >= 0 && m_parent->UseProgrammableVS() && RtxOptions::shouldConvertToLight(m_activeDrawCallState.materialData.getHash())) {
        const auto& fc = d3d9State().vsConsts.fConsts;
        constexpr int32_t kFConstCount = sizeof(fc) / sizeof(fc[0]);
        if (wvpIdx + 3 < kFConstCount) {
          m_activeDrawCallState.effectLightClipPos = Vector4(fc[wvpIdx].w, fc[wvpIdx + 1].w, fc[wvpIdx + 2].w, fc[wvpIdx + 3].w);
          m_activeDrawCallState.hasEffectLightClipPos = true;
        }
      }
    }
    m_activeDrawCallState.hasEffectLightTint = false;
    {
      const int32_t colorIdx = effectLightColorConstantIndex();
      if (colorIdx >= 0 && m_parent->UseProgrammableVS() && RtxOptions::shouldConvertToLight(m_activeDrawCallState.materialData.getHash())) {
        const auto& fc = d3d9State().vsConsts.fConsts;
        constexpr int32_t kFConstCount = sizeof(fc) / sizeof(fc[0]);
        if (colorIdx < kFConstCount) {
          m_activeDrawCallState.effectLightTint = Vector4(fc[colorIdx].x, fc[colorIdx].y, fc[colorIdx].z, fc[colorIdx].w);
          m_activeDrawCallState.hasEffectLightTint = true;
        }
      }
    }
    // Session 14: fire sprites light the scene (rtx.fireLightIntensity). Layout from the disassembly of VS_bd19d3ae.
    m_activeDrawCallState.fireLightSprites.clear();
    Vector3 beamColor(0.f);
    const bool isBeam = RtxBeamLights::intensity() > 0.f && RtxBeamLights::lookup(m_activeDrawCallState.materialData.getHash(), beamColor); // Session 14, run 192
    if (RtxOptions::fireLightIntensity() > 0.f && m_parent->UseProgrammableVS() &&
        (isBeam || lookupHash(RtxOptions::fireTextures(), m_activeDrawCallState.materialData.getHash()))) {
      const std::string vsName = d3d9State().vertexShader->GetCommonShader()->GetName();
      bool match = false;
      std::stringstream ss(RtxOptions::fireLightShaderNames());
      std::string token;
      while (std::getline(ss, token, ',')) {
        match |= !token.empty() && vsName.compare(0, token.size(), token) == 0;
      }
      if (isBeam) {
        static uint32_t sBeamLogged = 0;
        if (sBeamLogged < 80) {
          sBeamLogged++;
          const auto& fc0 = d3d9State().vsConsts.fConsts;
          Logger::info(str::format("[RTX-BeamLight] material=0x", std::hex, m_activeDrawCallState.materialData.getHash(), std::dec, " vs=", vsName, " match=", match," verts=", geoData.vertexCount, " idx=", geoData.indexCount, " c17=(", fc0[17].x, ",", fc0[17].y, ",", fc0[17].z, ",", fc0[17].w, ")"));
        }
      }
      if (match) {
        const auto& fc = d3d9State().vsConsts.fConsts;
        const uint32_t count = std::min((geoData.indexCount > 0 ? geoData.indexCount / 6 : geoData.vertexCount / 4), 119u);
        for (uint32_t i = 0; i < count; i++) {
          const Vector4& p = fc[16 + 2 * i];
          const Vector4& q = fc[17 + 2 * i];
          const Vector3 color(std::clamp(std::floor(q.x) / 512.f, 0.f, 1.f), std::clamp(2.f * (q.x - std::floor(q.x)), 0.f, 1.f), std::clamp(std::floor(q.y) / 512.f, 0.f, 1.f));
          const float alpha = std::clamp(2.f * (q.y - std::floor(q.y)), 0.f, 1.f);
          const Vector3 radiance = isBeam ? beamColor * (alpha * q.z * q.z * RtxBeamLights::intensity())
                                          : color * RtxOptions::fireLightColor() * (alpha * q.z * q.z * RtxOptions::fireLightIntensity());
          const Vector4 world(p.x, p.y, p.z, 1.f);
          const Vector4 clip(dot(fc[2], world), dot(fc[3], world), dot(fc[4], world), dot(fc[5], world));
          if (radiance.x > 1e-5f && std::isfinite(radiance.x) && clip.w > 1.f) {
            m_activeDrawCallState.fireLightSprites.push_back({ clip, radiance });
          }
        }
        static uint32_t sFireLogged = 0;
        static uint64_t sFireDraws = 0;
        if (sFireLogged < 300 && (sFireDraws++ % 50) == 0) {
          sFireLogged++;
          Logger::info(str::format("[RTX-FireLight] draw count=", count, " kept=", m_activeDrawCallState.fireLightSprites.size(),
            " c16=(", fc[16].x, ",", fc[16].y, ",", fc[16].z, ",", fc[16].w, ") c17=(", fc[17].x, ",", fc[17].y, ",", fc[17].z, ",", fc[17].w,
            ") c18=(", fc[18].x, ",", fc[18].y, ",", fc[18].z, ",", fc[18].w, ")"));
        }
      }
    }
    // Session 14 (AquaMark3), run 194: rtx.beamLights draws that are not VS_bd19d3ae particle batches (laser bolts of
    // VS_e8214a9e, flares of VS_5eb511a5) carry no object transform for Remix; the game bakes it into the vertex shader
    // constants. Find the constant rows that write oPos (dp4/m4x4 in the bytecode, scanned once per shader) and put the
    // light at the object's origin, through the fire-light groups.
    if (isBeam && m_activeDrawCallState.fireLightSprites.empty() && RtxBeamLights::drawRadiance() > 0.f &&
        m_parent->UseProgrammableVS() && d3d9State().vertexShader.ptr() != nullptr) {
      const auto& fc = d3d9State().vsConsts.fConsts;
      constexpr int32_t kConstCount = sizeof(fc) / sizeof(fc[0]);
      const D3D9CommonShader* vs = d3d9State().vertexShader->GetCommonShader();
      static std::unordered_map<const D3D9CommonShader*, int32_t> sPosRow;
      auto it = sPosRow.find(vs);
      if (it == sPosRow.end()) {
        int32_t row = -1;
        const auto& bc = vs->GetBytecode();
        const uint32_t* tok = reinterpret_cast<const uint32_t*>(bc.data());
        const size_t n = bc.size() / sizeof(uint32_t);
        for (size_t i = 1; i < n && row < 0;) {
          const uint32_t t = tok[i];
          if (t == 0x0000FFFFu) break;
          if ((t & 0x80000000u) == 0) {
            const uint32_t op = t & 0xFFFFu;
            if (op == 0xFFFEu) { i += 1 + ((t >> 16) & 0x7FFFu); continue; } // comment
            if (op == 0x51u || op == 0x30u) { i += 6; continue; }               // def / defi
            if (op == 0x2Fu) { i += 3; continue; }                              // defb
            if ((op == 0x09u /* dp4 */ || op == 0x14u /* m4x4 */) && i + 3 < n) {
              const uint32_t d = tok[i + 1];
              const uint32_t dType = ((d >> 28) & 0x7u) | ((d >> 8) & 0x18u);
              if (dType == 4u /* D3DSPR_RASTOUT */ && (d & 0x7FFu) == 0 /* oPos */) {
                for (size_t k = 2; k <= 3; k++) {
                  const uint32_t sp = tok[i + k];
                  const uint32_t sType = ((sp >> 28) & 0x7u) | ((sp >> 8) & 0x18u);
                  if (sType == 2u /* D3DSPR_CONST */ && (sp & 0x2000u) == 0) {
                    row = int32_t(sp & 0x7FFu);
                    break;
                  }
                }
              }
            }
            ++i;
            continue;
          }
          ++i;
        }
        it = sPosRow.emplace(vs, row).first;
        Logger::info(str::format("[RTX-BeamLight] shader ", vs->GetName(), " oPos constant row=", row));
      }
      const int32_t r = it->second;
      if (r >= 0 && r + 3 < kConstCount) {
        const Vector4 clip(fc[r].w, fc[r + 1].w, fc[r + 2].w, fc[r + 3].w);
        if (clip.w > 1.f && std::isfinite(clip.x) && std::isfinite(clip.w)) {
          m_activeDrawCallState.fireLightSprites.push_back({ clip, beamColor * RtxBeamLights::drawRadiance() });
          static uint32_t sBeamPlaced = 0;
          if (sBeamPlaced < 60) {
            sBeamPlaced++;
            Logger::info(str::format("[RTX-BeamLight] placed material=0x", std::hex, m_activeDrawCallState.materialData.getHash(), std::dec,
              " clip=(", clip.x, ",", clip.y, ",", clip.z, ",", clip.w, ") ndc=(", clip.x / clip.w, ",", clip.y / clip.w, ")"));
          }
        }
      }
    }
    // Explosion flashes: unit quads of the glow-sprite shader (c2-c5 = WVP, c7 = colour and opacity), recognised by their size.
    if (RtxOptions::fireLightIntensity() > 0.f && RtxOptions::fireLightFlashSize() > 0.f && m_parent->UseProgrammableVS() &&
        d3d9State().renderStates[D3DRS_ALPHABLENDENABLE] && d3d9State().renderStates[D3DRS_DESTBLEND] == D3DBLEND_ONE) {
      const auto& fc = d3d9State().vsConsts.fConsts;
      const float size = length(Vector3(fc[2].x, fc[2].y, fc[2].z)); // x scale of the projection is 1
      if (size >= RtxOptions::fireLightFlashSize() && size < 1000.f && fc[5].w > 1.f && geoData.vertexCount == 4) {
        const std::string vsName = d3d9State().vertexShader->GetCommonShader()->GetName();
        bool match = false;
        std::stringstream ss(spritePullShaderNames());
        std::string token;
        while (std::getline(ss, token, ',')) {
          match |= !token.empty() && vsName.compare(0, token.size(), token) == 0;
        }
        const float alpha = std::clamp(fc[7].w, 0.f, 1.f);
        if (match && alpha > 0.01f) {
          const Vector3 color(std::clamp(fc[7].x, 0.f, 1.f), 0.85f * std::clamp(fc[7].y, 0.f, 1.f), 0.6f * std::clamp(fc[7].z, 0.f, 1.f));
          m_activeDrawCallState.fireLightSprites.push_back({ Vector4(fc[2].w, fc[3].w, fc[4].w, fc[5].w), color * (0.5f * alpha * size * size * RtxOptions::fireLightIntensity()) });
          static uint32_t sFlashLogged = 0;
          static uint64_t sFlashDraws = 0;
          if (sFlashLogged < 400 && (sFlashDraws++ % 10) == 0) {
            sFlashLogged++;
            Logger::info(str::format("[RTX-FireLight] flash material=0x", std::hex, m_activeDrawCallState.materialData.getHash(), std::dec, " size=", size, " dist=", fc[5].w,
              " c7=(", fc[7].x, ",", fc[7].y, ",", fc[7].z, ",", fc[7].w, ")"));
          }
        }
      }
    }
    // Session 11: the game's own lights. AquaMark3's lit vertex shaders compute per-vertex lighting
    // from float constants, so Remix never sees a light and every surface away from an effect-light
    // sprite renders black. Copy the lights into the draw state; SceneManager::createGameLights
    // unprojects, merges and (optionally) creates them.
    m_activeDrawCallState.gameLightCount = 0;
    m_activeDrawCallState.hasGameHemisphere = false;
    {
      const int32_t wvpIdx = gameLightWvpConstantIndex();
      const int32_t firstIdx = gameLightFirstConstantIndex();
      if (wvpIdx >= 0 && firstIdx >= 5 && m_parent->UseProgrammableVS() && d3d9State().vertexShader.ptr() != nullptr) {
        const auto& fc = d3d9State().vsConsts.fConsts;
        constexpr int32_t kFConstCount = sizeof(fc) / sizeof(fc[0]);
        const D3D9CommonShader* vs = d3d9State().vertexShader->GetCommonShader();

        // Which float constants does this shader read? Scanned once per shader from its bytecode
        // (vs_1_x has no instruction lengths, so walk the tokens: parameter tokens have bit 31 set;
        // skip comments and def/defi/defb literal data).
        struct GameLightShaderInfo { uint32_t numLights = 0; bool hemisphere = false; };
        static std::unordered_map<const D3D9CommonShader*, GameLightShaderInfo> sShaderInfo;
        auto infoIt = sShaderInfo.find(vs);
        if (infoIt == sShaderInfo.end()) {
          std::vector<bool> used(kFConstCount, false);
          const auto& bc = vs->GetBytecode();
          const uint32_t* tok = reinterpret_cast<const uint32_t*>(bc.data());
          const size_t n = bc.size() / sizeof(uint32_t);
          for (size_t i = 1; i < n;) {
            const uint32_t t = tok[i];
            if (t == 0x0000FFFFu) break;
            if ((t & 0x80000000u) == 0) {
              const uint32_t op = t & 0xFFFFu;
              if (op == 0xFFFEu) { i += 1 + ((t >> 16) & 0x7FFFu); continue; } // comment
              if (op == 0x51u || op == 0x30u) { i += 6; continue; }               // def / defi
              if (op == 0x2Fu) { i += 3; continue; }                              // defb
              ++i;
              continue;
            }
            const uint32_t regType = ((t >> 28) & 0x7u) | ((t >> 8) & 0x18u);
            const uint32_t regNum = t & 0x7FFu;
            if (regType == 2u /* D3DSPR_CONST */ && (t & 0x2000u) == 0 && regNum < (uint32_t) kFConstCount) {
              used[regNum] = true;
            }
            ++i;
          }
          GameLightShaderInfo info;
          for (uint32_t k = 0; k < DrawCallState::kMaxGameLights; k++) {
            const int32_t base = firstIdx + 4 * (int32_t) k;
            if (base + 3 >= kFConstCount || !used[base] || !used[base + 2] || !used[base + 3]) break;
            info.numLights = k + 1;
          }
          info.hemisphere = used[firstIdx - 5] && used[firstIdx - 3] && used[firstIdx - 2] && used[firstIdx - 1];
          infoIt = sShaderInfo.emplace(vs, info).first;
          if (info.numLights > 0 || info.hemisphere) {
            Logger::info(str::format("[RTX-GameLight-VS] vs=", vs->GetName(), " lights=", info.numLights, " hemisphere=", info.hemisphere));
          }
        }
        const GameLightShaderInfo& info = infoIt->second;

        if ((info.numLights > 0 || info.hemisphere) && wvpIdx + 3 < kFConstCount) {
          const Vector4 m0 = fc[wvpIdx], m1 = fc[wvpIdx + 1], m2 = fc[wvpIdx + 2], m3 = fc[wvpIdx + 3];
          auto dot4 = [](const Vector4& a, const Vector4& b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; };
          uint32_t count = 0;
          for (uint32_t k = 0; k < info.numLights; k++) {
            const int32_t base = firstIdx + 4 * (int32_t) k;
            const Vector4& color = fc[base];
            if (color.x <= 0.f && color.y <= 0.f && color.z <= 0.f) continue; // light off
            const Vector4 p(fc[base + 3].x, fc[base + 3].y, fc[base + 3].z, 1.f);
            m_activeDrawCallState.gameLightClipPos[count] = Vector4(dot4(m0, p), dot4(m1, p), dot4(m2, p), dot4(m3, p));
            m_activeDrawCallState.gameLightColor[count] = color;
            m_activeDrawCallState.gameLightAtten[count] = fc[base + 2];
            ++count;
          }
          m_activeDrawCallState.gameLightCount = count;
          if (info.hemisphere) {
            m_activeDrawCallState.hasGameHemisphere = true;
            m_activeDrawCallState.gameHemisphere[0] = fc[firstIdx - 5];
            m_activeDrawCallState.gameHemisphere[1] = fc[firstIdx - 3];
            m_activeDrawCallState.gameHemisphere[2] = fc[firstIdx - 2];
            m_activeDrawCallState.gameHemisphere[3] = fc[firstIdx - 1];
          }

          // Raw constants for the first draws of each lit shader, and every distinct hemisphere set.
          static std::unordered_map<const D3D9CommonShader*, uint32_t> sDrawsLogged;
          uint32_t& logged = sDrawsLogged[vs];
          if (logged < 3) {
            ++logged;
            std::ostringstream os;
            os << "[RTX-GameLight-Draw] vs=" << vs->GetName() << " frame=" << m_parent->GetDXVKDevice()->getCurrentFrameId()
               << " active=" << count << "/" << info.numLights;
            for (uint32_t k = 0; k < info.numLights; k++) {
              const int32_t base = firstIdx + 4 * (int32_t) k;
              os << " L" << k << "{col=(" << fc[base].x << "," << fc[base].y << "," << fc[base].z << "," << fc[base].w << ")"
                 << " att=(" << fc[base + 2].x << "," << fc[base + 2].y << "," << fc[base + 2].z << "," << fc[base + 2].w << ")"
                 << " pos=(" << fc[base + 3].x << "," << fc[base + 3].y << "," << fc[base + 3].z << "," << fc[base + 3].w << ")}";
            }
            Logger::info(os.str());
          }
          if (info.hemisphere) {
            static std::unordered_set<XXH64_hash_t> sHemiSeen;
            const Vector4 hemi[3] = { fc[firstIdx - 5], fc[firstIdx - 3], fc[firstIdx - 2] };
            const XXH64_hash_t hemiHash = XXH64(hemi, sizeof(hemi), 0);
            if (sHemiSeen.size() < 300 && sHemiSeen.insert(hemiHash).second) {
              const Vector4& d = fc[firstIdx - 1];
              Logger::info(str::format("[RTX-GameLight-Hemi] vs=", vs->GetName(), " frame=", m_parent->GetDXVKDevice()->getCurrentFrameId(),
                " base=(", hemi[0].x, ",", hemi[0].y, ",", hemi[0].z, ",", hemi[0].w, ")",
                " sky=(", hemi[1].x, ",", hemi[1].y, ",", hemi[1].z, ")",
                " ground=(", hemi[2].x, ",", hemi[2].y, ",", hemi[2].z, ")",
                " dir=(", d.x, ",", d.y, ",", d.z, ")"));
            }
          }
        }
      }
    }
    if (RtxOptions::shouldConvertToLight(m_activeDrawCallState.materialData.getHash()) && d3d9State().vertexShader.ptr() != nullptr) {
      static std::set<std::pair<XXH64_hash_t, size_t>> sLoggedPairs;
      const D3D9CommonShader* vs = d3d9State().vertexShader->GetCommonShader();
      const size_t vsHash = DxvkShader::getHash(vs->GetShader(D3D9ShaderPermutations::None));
      {
        static uint64_t sConstDumpCount = 0;
        sConstDumpCount++;
        if (sConstDumpCount <= 40 || (sConstDumpCount % 2000) < 4) {
          const auto& fc = d3d9State().vsConsts.fConsts;
          std::ostringstream os;
          os << "[RTX-EffectLight-Consts] draw#" << sConstDumpCount << " material=0x" << std::hex << m_activeDrawCallState.materialData.getHash() << std::dec << " frame=" << m_parent->GetDXVKDevice()->getCurrentFrameId();
          const int regs[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51 };
          for (int r : regs) {
            os << " c" << r << "=(" << fc[r].x << "," << fc[r].y << "," << fc[r].z << "," << fc[r].w << ")";
          }
          Logger::info(os.str());
        }
      }
      if (sLoggedPairs.insert({ m_activeDrawCallState.materialData.getHash(), vsHash }).second) {
        Logger::info(str::format("[RTX-EffectLight-VS] material=0x", std::hex, m_activeDrawCallState.materialData.getHash(), std::dec,
          " vsHash=", vsHash, " vsName=", vs->GetName(), " vertexCount=", geoData.vertexCount, " indexCount=", geoData.indexCount,
          " worldT=(", d3d9State().transforms[GetTransformIndex(D3DTS_WORLD)][3].x, ",", d3d9State().transforms[GetTransformIndex(D3DTS_WORLD)][3].y, ",", d3d9State().transforms[GetTransformIndex(D3DTS_WORLD)][3].z, ")"));
      }
    }

    // For shader based drawcalls we also want to capture the vertex shader output
    const bool needVertexCapture = m_parent->UseProgrammableVS() && useVertexCapture();
    if (needVertexCapture) {
      prepareVertexCapture(vertexIndexOffset);

      // Diagnostic for rtx.rawVertexColorShaderNames: once per material, whether the VS-output
      // colour (oD0) is actually bound as color0 for this draw.
      if (!m_activeDrawCallState.materialData.isVertexColorBakedLighting && RtxOptions::vertexColorIsBakedLighting()) {
        static std::unordered_set<XXH64_hash_t> loggedRawVertexColorMaterials;
        if (loggedRawVertexColorMaterials.insert(m_activeDrawCallState.materialData.getHash()).second) {
          Logger::info(str::format("[RTX-RawVColor] material=0x", std::hex, m_activeDrawCallState.materialData.getHash(), std::dec,
                                   " vs=", d3d9State().vertexShader->GetCommonShader()->GetName(),
                                   " color0Captured=", geoData.color0Buffer.defined() ? 1 : 0,
                                   " ps=", m_parent->UseProgrammablePS() ? 1 : 0));
        }
      }
    }

    m_activeDrawCallState.usesVertexShader = m_parent->UseProgrammableVS();
    m_activeDrawCallState.usesPixelShader = m_parent->UseProgrammablePS();

    if (m_activeDrawCallState.usesVertexShader) {
      m_activeDrawCallState.programmableVertexShaderInfo = d3d9State().vertexShader->GetCommonShader()->GetInfo();
    }
    
    if (m_activeDrawCallState.usesPixelShader) {
      m_activeDrawCallState.programmablePixelShaderInfo = d3d9State().pixelShader->GetCommonShader()->GetInfo();
    }
    
    m_activeDrawCallState.cameraType = CameraType::Unknown;

    m_activeDrawCallState.minZ = std::clamp(d3d9State().viewport.MinZ, 0.0f, 1.0f);
    m_activeDrawCallState.maxZ = std::clamp(d3d9State().viewport.MaxZ, 0.0f, 1.0f);

    m_activeDrawCallState.zWriteEnable = d3d9State().renderStates[D3DRS_ZWRITEENABLE];
    m_activeDrawCallState.zEnable = d3d9State().renderStates[D3DRS_ZENABLE] == D3DZB_TRUE;
    
    // Now that the DrawCallState is complete, we can use heuristics for detection
    m_activeDrawCallState.setupCategoriesForHeuristics(m_seenCameraPositionsPrev.size(),
                                                       m_seenCameraPositions);

    if (RtxOptions::fogIgnoreSky() && m_activeDrawCallState.categories.test(InstanceCategories::Sky)) {
      m_activeDrawCallState.fogState.mode = D3DFOG_NONE;
    }

    // Ignore sky draw calls that are being drawn to a Raytraced Render Target
    // Raytraced Render Target scenes just use the same sky as the main scene, no need to duplicate them
    if (m_activeDrawCallState.isDrawingToRaytracedRenderTarget && m_activeDrawCallState.categories.test(InstanceCategories::Sky)) {
      return prepareFlagsForIgnoredDraws;
    }

    assert(status == RtxGeometryStatus::RayTraced);

    const bool preserveOriginalDraw = needVertexCapture;

    return
      PrepareDrawFlag::CommitToRayTracing |
      (m_activeDrawCallState.testCategoryFlags(CATEGORIES_REQUIRE_DRAW_CALL_STATE) ? PrepareDrawFlag::ApplyDrawState : 0) |
      (preserveOriginalDraw ? PrepareDrawFlag::PreserveDrawCallAndItsState : 0);
  }

  void D3D9Rtx::triggerInjectRTX() {
    // Flush any pending game and RTX work
    m_parent->Flush();

    // Send command to inject RTX
    m_parent->EmitCs([cReflexFrameId = GetReflexFrameId()](DxvkContext* ctx) {
      static_cast<RtxContext*>(ctx)->injectRTX(cReflexFrameId);
    });
  }

  void D3D9Rtx::CommitGeometryToRT(const DrawContext& drawContext) {
    ScopedCpuProfileZone();
    auto drawInfo = m_parent->GenerateDrawInfo(drawContext.PrimitiveType, drawContext.PrimitiveCount, m_parent->GetInstanceCount());

    DrawParameters params;
    params.instanceCount = drawInfo.instanceCount;
    params.vertexOffset = drawContext.BaseVertexIndex;
    params.firstIndex = drawContext.StartIndex;
    // DXVK overloads the vertexCount/indexCount in DrawInfo
    if (drawContext.Indexed) {
      params.indexCount = drawInfo.vertexCount; 
    } else {
      params.vertexCount = drawInfo.vertexCount;
    }

    submitStaticTerrain();
    submitActiveDrawCallState();

    m_parent->EmitCs([params, this](DxvkContext* ctx) {
      assert(dynamic_cast<RtxContext*>(ctx));
      DrawCallState drawCallState;
      if (m_drawCallStateQueue.pop(drawCallState)) {
        static_cast<RtxContext*>(ctx)->commitGeometryToRT(params, drawCallState);
      }
    });
  }

  void D3D9Rtx::submitActiveDrawCallState() {
    // We must be prepared for `push` failing here, this can happen, since we're pushing to a circular buffer, which 
    //  may not have room for new entries.  In such cases, we trust that the consumer thread will make space for us, and
    //  so we may just need to wait a little bit.
    while (!m_drawCallStateQueue.push(std::move(m_activeDrawCallState))) {
      Sleep(0);
    }
  }

  Future<SkinningData> D3D9Rtx::processSkinning(const RasterGeometry& geoData) {
    ScopedCpuProfileZone();

    static const auto kEmptySkinningFuture = Future<SkinningData>();

    if (m_parent->UseProgrammableVS()) {
      return kEmptySkinningFuture;
    }

    // Some games set vertex blend without enough data to actually do the blending, handle that logic below.

    const bool hasBlendWeight = geoData.blendWeightBuffer.defined();
    const bool hasBlendIndices = d3d9State().vertexDecl != nullptr ? d3d9State().vertexDecl->TestFlag(D3D9VertexDeclFlag::HasBlendIndices) : false;
    const bool indexedVertexBlend = hasBlendIndices && d3d9State().renderStates[D3DRS_INDEXEDVERTEXBLENDENABLE];

    if (d3d9State().renderStates[D3DRS_VERTEXBLEND] == D3DVBF_DISABLE) {
      return kEmptySkinningFuture;
    }

    if (d3d9State().renderStates[D3DRS_VERTEXBLEND] != D3DVBF_0WEIGHTS) {
      if (!hasBlendWeight) {
        return kEmptySkinningFuture;
      }
    } else if (!indexedVertexBlend) {
      return kEmptySkinningFuture;
    }

    // We actually have skinning data now, process it!

    uint32_t numBonesPerVertex = 0;
    switch (d3d9State().renderStates[D3DRS_VERTEXBLEND]) {
    case D3DVBF_0WEIGHTS: numBonesPerVertex = 1; break;
    case D3DVBF_1WEIGHTS: numBonesPerVertex = 2; break;
    case D3DVBF_2WEIGHTS: numBonesPerVertex = 3; break;
    case D3DVBF_3WEIGHTS: numBonesPerVertex = 4; break;
    }

    const uint32_t vertexCount = geoData.vertexCount;

    HashQuery blendIndices;
    // Analyze the vertex data and find the min and max bone indices used in this mesh.
    // The min index is used to detect a case when vertex blend is enabled but there is just one bone used in the mesh,
    // so we can drop the skinning pass. That is processed in RtxContext::commitGeometryToRT(...)
    if (indexedVertexBlend && geoData.blendIndicesBuffer.defined()) {
      auto& buffer = geoData.blendIndicesBuffer;

      blendIndices.pBase = (uint8_t*) buffer.mapPtr(buffer.offsetFromSlice());
      blendIndices.elementSize = imageFormatInfo(buffer.vertexFormat())->elementSize;
      blendIndices.stride = buffer.stride();
      blendIndices.size = blendIndices.stride * vertexCount;
      blendIndices.ref = buffer.buffer().ptr();

      // Acquire prevents the staging allocator from re-using this memory
      blendIndices.ref->acquire(DxvkAccess::Read);
      // Make sure we hold on to this reference while the hashing is in flight
      blendIndices.ref->incRef();
    } else {
      blendIndices.ref = nullptr;
    }

    // Copy bones up to the max bone we have registered so far.
    const uint32_t maxBone = m_maxBone > 0 ? m_maxBone : 255;
    const uint32_t startBoneTransform = GetTransformIndex(D3DTS_WORLDMATRIX(0));

    const uint32_t nMat = maxBone + 1;
    const Matrix4* const boneMatrices = m_stagedBones.stageBones(
        d3d9State().transforms.data() + startBoneTransform, nMat);

    return m_pGeometryWorkers->Schedule([boneMatrices, blendIndices, numBonesPerVertex, vertexCount]()->SkinningData {
      ScopedCpuProfileZone();
      uint32_t numBones = numBonesPerVertex;

      int minBoneIndex = 0;
      if (blendIndices.ref) {
        const uint8_t* pBlendIndices = blendIndices.pBase;
        // Find out how many bone indices are specified for each vertex.
        // This is needed to find out the min bone index and ignore the padding zeroes.
        int maxBoneIndex = -1;
        if (!getMinMaxBoneIndices(pBlendIndices, blendIndices.stride, vertexCount, numBonesPerVertex, minBoneIndex, maxBoneIndex)) {
          minBoneIndex = 0;
          maxBoneIndex = 0;
        }
        numBones = maxBoneIndex + 1;

        // Release this memory back to the staging allocator
        blendIndices.ref->release(DxvkAccess::Read);
        blendIndices.ref->decRef();
      }

      // Pass bone data to RT back-end

      SkinningData skinningData;
      skinningData.pBoneMatrices.reserve(numBones);

      for (uint32_t n = 0; n < numBones; n++) {
        skinningData.pBoneMatrices.push_back(boneMatrices[n]);
      }

      skinningData.minBoneIndex = minBoneIndex;
      skinningData.numBones = numBones;
      skinningData.numBonesPerVertex = numBonesPerVertex;
      skinningData.computeHash(); // Computes the hash and stores it in the skinningData itself

      return skinningData;
    });
  }

  template<bool FixedFunction>
  bool D3D9Rtx::processTextures() {
    // We don't support full legacy materials in fixed function mode yet..
    // This implementation finds the most relevant textures bound from the
    // following criteria:
    //   - Texture actually bound (and used) by stage
    //   - First N textures bound to a specific texcoord index
    //   - Prefer lowest texcoord index
    // In non-fixed function (shaders), take the first N textures.

    // Used args for a given operation.
    auto ArgsMask = [](DWORD Op) {
      switch (Op) {
      case D3DTOP_DISABLE:
        return 0b000u; // No Args
      case D3DTOP_SELECTARG1:
      case D3DTOP_PREMODULATE:
        return 0b010u; // Arg 1
      case D3DTOP_SELECTARG2:
        return 0b100u; // Arg 2
      case D3DTOP_MULTIPLYADD:
      case D3DTOP_LERP:
        return 0b111u; // Arg 0, 1, 2
      default:
        return 0b110u; // Arg 1, 2
      }
    };

    // Currently we only support 2 textures
    constexpr uint32_t NumTexcoordBins = FixedFunction ? (D3DDP_MAXTEXCOORD * LegacyMaterialData::kMaxSupportedTextures) : LegacyMaterialData::kMaxSupportedTextures;

    bool useStageTextureFactorBlending = true;
    bool useMultipleStageTextureFactorBlending = false;

    // Build a mapping of texcoord indices to stage
    const uint8_t kInvalidStage = 0xFF;
    uint8_t texcoordIndexToStage[NumTexcoordBins];
    if constexpr (FixedFunction) {
      memset(&texcoordIndexToStage[0], kInvalidStage, sizeof(texcoordIndexToStage));
      for (uint32_t stage = 0; stage < caps::TextureStageCount; stage++) {
        auto isTextureFactorBlendingEnabled = [&](const auto& tss) -> bool {
          const auto colorOp = tss[DXVK_TSS_COLOROP];
          const auto alphaOp = tss[DXVK_TSS_ALPHAOP];

          if (colorOp == D3DTOP_DISABLE && alphaOp == D3DTOP_DISABLE)
            return false;

          const auto a1c = tss[DXVK_TSS_COLORARG1] & D3DTA_SELECTMASK;
          const auto a2c = tss[DXVK_TSS_COLORARG2] & D3DTA_SELECTMASK;
          const auto a1a = tss[DXVK_TSS_ALPHAARG1] & D3DTA_SELECTMASK;
          const auto a2a = tss[DXVK_TSS_ALPHAARG2] & D3DTA_SELECTMASK;

          // If previous stage wrote to TEMP the prior result source this stage
          // should read is D3DTA_TEMP otherwise its D3DTA_CURRENT.
          DWORD prevResultSel = D3DTA_CURRENT;
          if (stage != 0) {
            const auto& prev = d3d9State().textureStages[stage - 1];
            const auto resultArg = prev[DXVK_TSS_RESULTARG] & D3DTA_SELECTMASK;
            prevResultSel = (resultArg == D3DTA_TEMP) ? D3DTA_TEMP : D3DTA_CURRENT;
          }

          auto isModulate = [](DWORD op) {
            return op == D3DTOP_MODULATE || op == D3DTOP_MODULATE2X || op == D3DTOP_MODULATE4X;
          };

          const bool colorMul =
            isModulate(colorOp) &&
            ((a1c == D3DTA_TFACTOR && a2c == prevResultSel) ||
             (a2c == D3DTA_TFACTOR && a1c == prevResultSel));

          const bool alphaMul =
            isModulate(alphaOp) &&
            ((a1a == D3DTA_TFACTOR && a2a == prevResultSel) ||
             (a2a == D3DTA_TFACTOR && a1a == prevResultSel));

          return colorMul || alphaMul;
        };

        // Support texture factor blending besides the first stage. Currently, we only support 1 additional stage tFactor blending.
        // Note: If the tFactor is disabled for current texture (useStageTextureFactorBlending) then we should ignore the multiple stage tFactor blendings.
        bool isCurrentStageTextureFactorBlendingEnabled = false;
        if (useStageTextureFactorBlending &&
            RtxOptions::enableMultiStageTextureFactorBlending() &&
            stage != 0 &&
            isTextureFactorBlendingEnabled(d3d9State().textureStages[stage])) {
          isCurrentStageTextureFactorBlendingEnabled = true;
          useMultipleStageTextureFactorBlending = true;
        }

        if (d3d9State().textures[stage] == nullptr)
          continue;

        const auto& data = d3d9State().textureStages[stage];

        // Subsequent stages do not occur if this is true.
        if (data[DXVK_TSS_COLOROP] == D3DTOP_DISABLE)
          break;

        const std::uint32_t argsMask = ArgsMask(data[DXVK_TSS_COLOROP]) | ArgsMask(data[DXVK_TSS_ALPHAOP]);
        const auto firstTexMask  = ((data[DXVK_TSS_COLORARG0] & D3DTA_SELECTMASK) == D3DTA_TEXTURE) || ((data[DXVK_TSS_ALPHAARG0] & D3DTA_SELECTMASK) == D3DTA_TEXTURE);
        const auto secondTexMask = ((data[DXVK_TSS_COLORARG1] & D3DTA_SELECTMASK) == D3DTA_TEXTURE) || ((data[DXVK_TSS_ALPHAARG1] & D3DTA_SELECTMASK) == D3DTA_TEXTURE);
        const auto thirdTexMask  = ((data[DXVK_TSS_COLORARG2] & D3DTA_SELECTMASK) == D3DTA_TEXTURE) || ((data[DXVK_TSS_ALPHAARG2] & D3DTA_SELECTMASK) == D3DTA_TEXTURE);
        const std::uint32_t texMask =
          (firstTexMask  ? 0b001 : 0) |
          (secondTexMask ? 0b010 : 0) |
          (thirdTexMask  ? 0b100 : 0);

        // Is texture used?
        if ((argsMask & texMask) == 0)
          continue;

        D3D9CommonTexture* texture = GetCommonTexture(d3d9State().textures[stage]);

        // Remix can only handle 2D textures - no volumes.
        if (texture->GetType() != D3DRTYPE_TEXTURE && (!allowCubemaps() || texture->GetType() != D3DRTYPE_CUBETEXTURE)) {
          continue;
        }

        const XXH64_hash_t texHash = texture->GetSampleView(true)->image()->getHash();

        // Currently we only support regular textures, skip lightmaps.
        if (lookupHash(RtxOptions::lightmapTextures(), texHash)) {
          continue;
        }

        // Allow for two stage candidates per texcoord index
        const uint32_t texcoordIndex = data[DXVK_TSS_TEXCOORDINDEX] & 0b111;
        const uint32_t candidateIndex = texcoordIndex * LegacyMaterialData::kMaxSupportedTextures;
        const uint32_t subIndex = (texcoordIndexToStage[candidateIndex] == kInvalidStage) ? 0 : 1;

        // Don't override if candidate exists
        if (texcoordIndexToStage[candidateIndex + subIndex] == kInvalidStage)
          texcoordIndexToStage[candidateIndex + subIndex] = stage;

        // Check if texture factor blending is enabled for the first stage
        if (useStageTextureFactorBlending && stage == 0) {
          isCurrentStageTextureFactorBlendingEnabled = isTextureFactorBlendingEnabled(d3d9State().textureStages[stage]);
        }

        // Check if texture factor blending is enabled
        if (isCurrentStageTextureFactorBlendingEnabled &&
            lookupHash(RtxOptions::ignoreBakedLightingTextures(), texHash)) {
          useStageTextureFactorBlending = false;
          useMultipleStageTextureFactorBlending = false;
        }
      }
    }

    // Find the ideal textures for raytracing, initialize the data to invalid (out of range) to unbind unused textures
    uint32_t firstStage = 0;
    // rtx.pixelShaderSkipTextures: in the shader path Remix takes stages 0, 1, ... in order and
    // ignores rtx.lightmapTextures. AquaMark3 has pixel-shader draws whose stage 0 is a projected
    // layer and whose diffuse is at stage 1 (VS writes oT1 = v3); listing the stage-0 hash here
    // makes the walk skip it. Kept separate from lightmapTextures so the water surface (stage 0 =
    // the caustic, which is in lightmapTextures) is not affected.
    static const std::unordered_set<XXH64_hash_t> psSkipTextures = []() {
      std::unordered_set<XXH64_hash_t> hashes;
      std::stringstream ss(pixelShaderSkipTextures());
      std::string token;
      while (std::getline(ss, token, ',')) {
        if (!token.empty()) {
          hashes.insert(XXH64_hash_t(std::strtoull(token.c_str(), nullptr, 16)));
        }
      }
      return hashes;
    }();
    uint32_t shaderStageCursor = 0;
    for (uint32_t idx = 0, textureID = 0; idx < NumTexcoordBins && textureID < LegacyMaterialData::kMaxSupportedTextures; idx++) {
      uint8_t stage;
      if constexpr (FixedFunction) {
        stage = texcoordIndexToStage[idx];
      } else {
        if (psSkipTextures.empty() && !pixelShaderSkipLightmapTextures()) {
          stage = uint8_t(textureID);
        } else {
          // Session 9: optionally also skip rtx.lightmapTextures. AquaMark3's lit-object pixel
          // shaders (FS_d448a559, FS_3d94ff61, FS_bf9a33ea, FS_82882e53, FS_2f8e5b0a) bind the
          // caustic at stage 0 and a lightmap at stage 1 before the real diffuse, so ~17 object
          // types rendered with the caustic as albedo (black with white veins).
          auto isSkipped = [&](uint32_t s) {
            const XXH64_hash_t h = GetCommonTexture(d3d9State().textures[s])->GetSampleView(true)->image()->getHash();
            return psSkipTextures.count(h) != 0 ||
                   (pixelShaderSkipLightmapTextures() && lookupHash(RtxOptions::lightmapTextures(), h));
          };
          while (shaderStageCursor < caps::TextureStageCount && d3d9State().textures[shaderStageCursor] != nullptr &&
                 isSkipped(shaderStageCursor)) {
            ++shaderStageCursor;
          }
          if (shaderStageCursor >= caps::TextureStageCount) {
            break;
          }
          stage = uint8_t(shaderStageCursor++);
        }
      }
      if (stage == kInvalidStage || d3d9State().textures[stage] == nullptr)
        continue;

      D3D9CommonTexture* pTexInfo = GetCommonTexture(d3d9State().textures[stage]);
      assert(pTexInfo != nullptr);

      // Send the texture stage state for first texture slot (or 0th stage if no texture)
      if (textureID == 0) {
        // ColorTexture2 is optional and currently only used as RayPortal material, the material type will be checked in the submitDrawState.
        // So we don't use it to check valid drawcall or not here.
        if (pTexInfo->GetImage()->getHash() == kEmptyHash) {
          ONCE(Logger::info("[RTX-Compatibility-Info] Texture 0 without valid hash detected, skipping drawcall."));
          return false;
        }

        // In the shader path the albedo normally comes from stage 0, so firstStage stays 0. When
        // rtx.pixelShaderSkipTextures moved the albedo to a later stage, use that stage's texture
        // stage state too: AquaMark3's instanced fern cards (FS_2c80ee2a, albedo at stage 1) have
        // stage 0 = ADD(diffuse, texture), which with white vertex colour made them solid white.
        if (FixedFunction || stage != 0) {
          firstStage = stage;
        }
      }

      D3D9SamplerKey key = m_parent->CreateSamplerKey(stage);
      XXH64_hash_t samplerHash = D3D9SamplerKeyHash{}(key);

      Rc<DxvkSampler> sampler;
      auto samplerIt = m_samplerCache.find(samplerHash);
      if (samplerIt != m_samplerCache.end()) {
        sampler = samplerIt->second;
      } else {
        const auto samplerInfo = m_parent->DecodeSamplerKey(key);
        sampler = m_parent->GetDXVKDevice()->createSampler(samplerInfo);
        m_samplerCache.insert(std::make_pair(samplerHash, sampler));
      }

      // Cache the slot we want to bind
      const bool srgb = d3d9State().samplerStates[stage][D3DSAMP_SRGBTEXTURE] & 0x1;
      m_activeDrawCallState.materialData.colorTextures[textureID] = TextureRef(pTexInfo->GetSampleView(srgb));
      m_activeDrawCallState.materialData.samplers[textureID] = sampler;

      auto shaderSampler = RemapStateSamplerShader(stage);
      m_activeDrawCallState.materialData.colorTextureSlot[textureID] = computeResourceSlotId(shaderSampler.first, DxsoBindingType::Image, uint32_t(shaderSampler.second));

      ++textureID;
    }

    // Update the drawcall state with texture stage info
    setTextureStageState(d3d9State(), firstStage, useStageTextureFactorBlending, useMultipleStageTextureFactorBlending,
                         m_activeDrawCallState.materialData, m_activeDrawCallState.transformData);

    if (m_parent->UseProgrammableVS() && d3d9State().vertexShader.ptr() != nullptr) {
      const D3D9CommonShader* vs = d3d9State().vertexShader->GetCommonShader();
      if (terrainDetailUvScale() != 1.0f && matchesShaderPrefix(vs, terrainTintShaderNames())) {
        const float s = terrainDetailUvScale();
        // The shader computes uv = world.xy * c19.zw + c19.xy and the game re-centres c19.xy by whole tiles as the camera moves.
        // Scaled by 0.5 that became half-tile jumps of the ground texture, so take the offset out: uv depends on the world position only.
        const Vector4& uvConst = d3d9State().vsConsts.fConsts[19];
        static uint32_t sUvLogged = 0;
        static Vector4 sLastUv(0.f);
        if (sUvLogged < 60 && (uvConst.x != sLastUv.x || uvConst.y != sLastUv.y)) {
          sUvLogged++;
          sLastUv = uvConst;
          Logger::info(str::format("[RTX-TerrainUv] frame=", GetReflexFrameId(), " c19=(", uvConst.x, ",", uvConst.y, ",", uvConst.z, ",", uvConst.w, ")"));
        }
        m_activeDrawCallState.transformData.textureTransform = Matrix4(Vector4(s, 0.f, 0.f, 0.f), Vector4(0.f, s, 0.f, 0.f), Vector4(0.f, 0.f, 1.f, 0.f), Vector4(-s * uvConst.x, -s * uvConst.y, 0.f, 1.f));
      }
      if (matchesShaderPrefix(vs, fadeAlphaShaderNames())) {
        auto& mat = m_activeDrawCallState.materialData;
        mat.textureColorArg1Source = RtTextureArgSource::Texture;
        mat.textureColorOperation = DxvkRtTextureOperation::SelectArg1;
        mat.textureAlphaArg1Source = RtTextureArgSource::Texture;
        mat.textureAlphaArg2Source = RtTextureArgSource::VertexColor0;
        mat.textureAlphaOperation = DxvkRtTextureOperation::Modulate;
      }
    }

    // rtx.rawVertexColorShaderNames: AquaMark3's instanced smoke shader (VS_bd19d3ae) writes each
    // particle's grey tint and fade into oD0 (stage 0 = MODULATE diffuse x texture). With
    // vertexColorIsBakedLighting the material shader divides RGB by its max component and mixes it
    // 40 % toward white, so every grey particle came out white. Use the colour as-is for these.
    if (m_parent->UseProgrammableVS() && d3d9State().vertexShader.ptr() != nullptr) {
      static const std::vector<std::string> rawVertexColorShaderPrefixes = []() {
        std::vector<std::string> prefixes;
        std::stringstream ss(rawVertexColorShaderNames());
        std::string token;
        while (std::getline(ss, token, ',')) {
          if (!token.empty()) {
            prefixes.push_back(token);
          }
        }
        return prefixes;
      }();
      if (!rawVertexColorShaderPrefixes.empty()) {
        const std::string vsName = d3d9State().vertexShader->GetCommonShader()->GetName();
        // Session 14: "VS_xxxx:add" limits a shader to its additive draws (DESTBLEND = ONE).
        const bool additive = d3d9State().renderStates[D3DRS_ALPHABLENDENABLE] != 0 && d3d9State().renderStates[D3DRS_DESTBLEND] == D3DBLEND_ONE;
        for (const auto& entry : rawVertexColorShaderPrefixes) {
          const size_t colon = entry.find(':');
          if (colon != std::string::npos && !additive) {
            continue;
          }
          const std::string prefix = entry.substr(0, colon);
          if (vsName.compare(0, prefix.size(), prefix) == 0) {
            m_activeDrawCallState.materialData.isVertexColorBakedLighting = false;
            break;
          }
        }
      }
    }

    if (d3d9State().textures[firstStage]) {
      m_activeDrawCallState.setupCategoriesForTexture();

      // Track the texture hash before checking if it should be ignored
      // This ensures we track all textures sent by the game, not just the ones that are actually rendered.
      const XXH64_hash_t textureHash = m_activeDrawCallState.materialData.getColorTexture().getImageHash();

      // Flag smooth normals category at the d3d9 layer
      m_activeDrawCallState.setCategory(InstanceCategories::SmoothNormals, lookupHash(RtxOptions::smoothNormalsTextures(), textureHash));
      if (textureHash != kEmptyHash) {
        m_parent->EmitCs([textureHash](DxvkContext* ctx) {
          static_cast<RtxContext*>(ctx)->getSceneManager().trackReplacementMaterialHash(textureHash);
        });
      }
      
      // Check if an ignore texture is bound
      if (m_activeDrawCallState.getCategoryFlags().test(InstanceCategories::Ignore)) {
        return false;
      }

      if (m_activeDrawCallState.testCategoryFlags(InstanceCategories::Terrain)) {
        if (RtxOptions::terrainAsDecalsEnabledIfNoBaker() && !TerrainBaker::enableBaking()) {

          m_activeDrawCallState.removeCategory(InstanceCategories::Terrain);
          m_activeDrawCallState.setCategory(InstanceCategories::DecalStatic, true);

          // modulate to compensate the multilayer blending
          DxvkRtTextureOperation& texop = m_activeDrawCallState.materialData.textureColorOperation;
          if (RtxOptions::terrainAsDecalsAllowOverModulate()) {
            if (texop == DxvkRtTextureOperation::Modulate2x || texop == DxvkRtTextureOperation::Modulate4x) {
              texop = DxvkRtTextureOperation::Force_Modulate2x;
            }
          }
        }
      }

      if (!m_forceGeometryCopy && RtxOptions::alwaysCopyDecalGeometries()) {
        // Only poke decal hashes when option is enabled.
        m_forceGeometryCopy |= m_activeDrawCallState.testCategoryFlags(CATEGORIES_REQUIRE_GEOMETRY_COPY);
      }
    }

    m_texcoordIndex = d3d9State().textureStages[firstStage][DXVK_TSS_TEXCOORDINDEX];

    // With a programmable vertex shader, D3DTSS_TEXCOORDINDEX is ignored by D3D9 and is simply its
    // default (= stage number), so using it to pick the input TEXCOORD set is wrong whenever the
    // chosen albedo is not at stage 0. AquaMark3 meshes carry TEXCOORD0/1 and every shader feeds the
    // diffuse from TEXCOORD0 (mov oTn, v3); picking stage 1/2 made Remix read TEXCOORD1 (lightmap
    // UVs) or, for a missing TEXCOORD2, fall back to the VS's oT0 (projected caustic coords), which
    // rendered vehicles as flat per-face colours.
    if (shaderTexcoordIndex() >= 0 && m_parent->UseProgrammableVS()) {
      m_texcoordIndex = uint32_t(shaderTexcoordIndex());
    }

    return true;
  }

  PrepareDrawFlags D3D9Rtx::PrepareDrawGeometryForRT(const bool indexed, const DrawContext& context) {
    if (!RtxOptions::enableRaytracing() || !m_enableDrawCallConversion) {
      return PrepareDrawFlag::PreserveDrawCallAndItsState;
    }

    m_parent->PrepareTextures();

    IndexContext indices;
    if (indexed) {
      D3D9CommonBuffer* ibo = GetCommonBuffer(d3d9State().indices);
      assert(ibo != nullptr);

      indices.ibo = ibo;
      indices.indexBuffer = ibo->GetMappedSlice();
      indices.indexType = DecodeIndexType(ibo->Desc()->Format);
    }

    // Copy over the vertex buffers that are actually required
    VertexContext vertices[caps::MaxStreams];
    for (uint32_t i = 0; i < caps::MaxStreams; i++) {
      const auto& dx9Vbo = d3d9State().vertexBuffers[i];
      auto* vbo = GetCommonBuffer(dx9Vbo.vertexBuffer);
      if (vbo != nullptr) {
        vertices[i].stride = dx9Vbo.stride;
        vertices[i].offset = dx9Vbo.offset;
        vertices[i].buffer = vbo->GetBufferSlice<D3D9_COMMON_BUFFER_TYPE_MAPPING>();
        vertices[i].mappedSlice = vbo->GetMappedSlice();
        vertices[i].pVBO = vbo;

        // If staging upload has been enabled on a buffer then previous buffer lock:
        //   a) triggered a pipeline stall (overlapped mapped ranges, improper flags etc)
        //   b) does not have D3DLOCK_DONOTWAIT, or was in use at Map()
        // 
        // Buffers with staged uploads may have contents valid ONLY until next Map().
        // We must NOT use such buffer directly and have to always copy the contents.
        vertices[i].canUseBuffer = vbo->DoesStagingBufferUploads() == false;
      }
    }

    return internalPrepareDraw(indices, vertices, context);
  }

  PrepareDrawFlags D3D9Rtx::PrepareDrawUPGeometryForRT(const bool indexed,
                                                       const D3D9BufferSlice& buffer,
                                                       const D3DFORMAT indexFormat,
                                                       const uint32_t indexSize,
                                                       const uint32_t indexOffset,
                                                       const uint32_t vertexSize,
                                                       const uint32_t vertexStride,
                                                       const DrawContext& drawContext) {
    if (!RtxOptions::enableRaytracing() || !m_enableDrawCallConversion) {
      return PrepareDrawFlag::PreserveDrawCallAndItsState;
    }

    m_parent->PrepareTextures();

    // 'buffer' - contains vertex + index data (packed in that order)

    IndexContext indices;
    if (indexed) {
      indices.indexBuffer = buffer.slice.getSliceHandle(indexOffset, indexSize);
      indices.indexType = DecodeIndexType(static_cast<D3D9Format>(indexFormat));
    }

    VertexContext vertices[caps::MaxStreams];
    vertices[0].stride = vertexStride;
    vertices[0].offset = 0;
    vertices[0].buffer = buffer.slice.subSlice(0, vertexSize);
    vertices[0].mappedSlice = buffer.slice.getSliceHandle(0, vertexSize);
    vertices[0].canUseBuffer = true;

    return internalPrepareDraw(indices, vertices, drawContext);
  }

  void D3D9Rtx::ResetSwapChain(const D3DPRESENT_PARAMETERS& presentationParameters) {
    // Early out if the cached present parameters are not out of date

    if (m_activePresentParams.has_value()) {
      if (
        m_activePresentParams->BackBufferWidth == presentationParameters.BackBufferWidth &&
        m_activePresentParams->BackBufferHeight == presentationParameters.BackBufferHeight &&
        m_activePresentParams->BackBufferFormat == presentationParameters.BackBufferFormat &&
        m_activePresentParams->BackBufferCount == presentationParameters.BackBufferCount &&
        m_activePresentParams->MultiSampleType == presentationParameters.MultiSampleType &&
        m_activePresentParams->MultiSampleQuality == presentationParameters.MultiSampleQuality &&
        m_activePresentParams->SwapEffect == presentationParameters.SwapEffect &&
        m_activePresentParams->hDeviceWindow == presentationParameters.hDeviceWindow &&
        m_activePresentParams->Windowed == presentationParameters.Windowed &&
        m_activePresentParams->EnableAutoDepthStencil == presentationParameters.EnableAutoDepthStencil &&
        m_activePresentParams->AutoDepthStencilFormat == presentationParameters.AutoDepthStencilFormat &&
        m_activePresentParams->Flags == presentationParameters.Flags &&
        m_activePresentParams->FullScreen_RefreshRateInHz == presentationParameters.FullScreen_RefreshRateInHz &&
        m_activePresentParams->PresentationInterval == presentationParameters.PresentationInterval
      ) {
        return;
      }
    }

    // Cache the present parameters
    m_activePresentParams = presentationParameters;

    // Inform the backend about potential presenter update
    m_parent->EmitCs([cWidth = m_activePresentParams->BackBufferWidth,
                      cHeight = m_activePresentParams->BackBufferHeight](DxvkContext* ctx) {
      static_cast<RtxContext*>(ctx)->resetScreenResolution({ cWidth, cHeight , 1 });
    });
  }

  void D3D9Rtx::EndFrame(const Rc<DxvkImage>& targetImage, bool callInjectRtx) {
    const auto currentReflexFrameId = GetReflexFrameId();
    
    // Flush any pending game and RTX work
    m_parent->Flush();

    // Inform backend of end-frame
    m_parent->EmitCs([currentReflexFrameId, targetImage, callInjectRtx](DxvkContext* ctx) { 
      static_cast<RtxContext*>(ctx)->endFrame(currentReflexFrameId, targetImage, callInjectRtx); 
    });

    // Reset for the next frame
    m_rtxInjectTriggered = false;
    m_drawCallID = 0;
    m_seenCameraPositionsPrev = std::move(m_seenCameraPositions);

    m_stagedBones.clear();
  }

  void D3D9Rtx::OnPresent(const Rc<DxvkImage>& targetImage) {
    // Inform backend of present
    m_parent->EmitCs([targetImage](DxvkContext* ctx) { static_cast<RtxContext*>(ctx)->onPresent(targetImage); });
  }
}
