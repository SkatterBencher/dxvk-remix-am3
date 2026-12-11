#pragma once

#include "d3d9_state.h"
#include "../dxvk/dxvk_buffer.h"
#include "../util/util_threadpool.h"

#include <array>
#include <memory>
#include <vector>
#include <optional>

namespace dxvk {
  struct D3D9BufferSlice;
  class DxvkDevice;

  enum class D3D9RtxFlag : uint32_t {
    DirtyLights,
    DirtyClipPlanes,
  };

  using D3D9RtxFlags = Flags<D3D9RtxFlag>;

  namespace PrepareDrawFlag {
    enum {
      Ignore                      = 0,
      CommitToRayTracing          = 1 << 0, // Process the current state as a part of ray tracing
      ApplyDrawState              = 1 << 1, // Submit draw state to dxvk-cs, so it can be used to issue original or non-original draw calls (e.g. terrain, sky)
      OriginalDrawCall            = 1 << 2, // Issue the original draw call
      PreserveDrawCallAndItsState = ApplyDrawState | OriginalDrawCall,
    };
  }
  using PrepareDrawFlags = uint32_t;

  //This class handles all of the RTX operations that are required from the D3D9 side.
  struct D3D9Rtx {
    friend class ImGUI; // <-- we want to modify these values directly.

    D3D9Rtx(D3D9DeviceEx* d3d9Device, bool enableDrawCallConversion = true);

    RTX_OPTION("rtx", bool, orthographicIsUI, true, "When enabled, draw calls that are orthographic will be considered as UI.");
    RTX_OPTION("rtx", bool, preTransformedVerticesIsUI, false, "When enabled, draw calls using pre-transformed (screen-space) vertices will be considered as UI. This is typical for D3D8/D3D9 games that render UI with RHW vertices.");
    RTX_OPTION("rtx", bool, allowCubemaps, false, "When enabled, cubemaps from the game are processed through Remix, but they may not render correctly.");
    RTX_OPTION("rtx", bool, useVertexCapture, true, "When enabled, injects code into the original vertex shader to capture final shaded vertex positions.  Is useful for games using simple vertex shaders, that still also set the fixed function transform matrices.");
    RTX_OPTION("rtx", bool, useVertexCapturedNormals, true, "When enabled, vertex normals are read from the input assembler and used in raytracing.  This doesn't always work as normals can be in any coordinate space, but can help sometimes.");
    RTX_OPTION("rtx", bool, useVertexCapturedTexcoords, false, "When enabled, vertex shader output texcoords always override input texcoords from the vertex declaration. Enable for games where the vertex shader applies meaningful UV transformations that should be used for ray tracing (e.g. animated UVs via shader constants).");
    RTX_OPTION("rtx", int32_t, effectLightWvpConstantIndex, -1, "When >= 0, for draw calls whose material is tagged in rtx.lightConverter, read the fused world-view-projection matrix from vertex shader float constants [index, index+3] and place the effect light at the unprojected object-space origin. For games whose sprites are origin-centred quads transformed entirely in the vertex shader. -1 disables.");
    RTX_OPTION("rtx", int32_t, effectLightColorConstantIndex, -1, "When >= 0, for draw calls whose material is tagged in rtx.lightConverter and that use a programmable vertex shader, read the sprite's colour from vertex shader float constant [index] (rgb = colour, w = opacity/fade, e.g. \"mad oD0, c7, v2, c6\") and scale the effect light by rgb * w, instead of using the legacy material diffuse. Faded-out sprites then spawn no light, and red/green/brown sprites spawn red/green/brown light. -1 disables.");
    RTX_OPTION("rtx", int32_t, gameLightWvpConstantIndex, -1, "When >= 0, extract the game's own lights from vertex shaders that compute per-vertex lighting from float constants (AquaMark3: hemisphere ambient at c51/c53/c54/c55, point lights at rtx.gameLightFirstConstantIndex + 4k = colour, +2 = attenuation, +3 = object-space position). Lit shaders are detected by scanning their bytecode for reads of those registers. The fused world-view-projection matrix rows are read from [index, index+3] to move the light positions to clip space. -1 disables.");
    RTX_OPTION("rtx", int32_t, gameLightFirstConstantIndex, 56, "First point-light register for rtx.gameLightWvpConstantIndex (colour of light 0; light k uses this + 4k). The hemisphere ambient registers are this - 5 (base), - 3 (sky colour), - 2 (ground colour), - 1 (direction).");
    RTX_OPTION("rtx", int32_t, uiOrthoWvpConstantIndex, -1, "When >= 0, a draw whose vertex shader name starts with one of rtx.uiVertexShaderNames is treated as UI when depth testing is off and vertex shader float constant [index + 3] (the row that produces clip-space w for an \"m4x4 oPos, v0, cN\" shader) has zero x and y, i.e. its transform is flat/orthographic (AquaMark3 uses w = 10*z + 10000, not (0, 0, 0, 1)). For games that draw their 2D HUD through a programmable vertex shader, which the built-in rtx.orthographicIsUI check skips. -1 disables.");
    RTX_OPTION("rtx", int32_t, shaderTexcoordIndex, -1, "When >= 0, draws with a programmable vertex shader read texture coordinates from the input TEXCOORD set with this usage index, instead of the D3DTSS_TEXCOORDINDEX of the stage chosen as albedo (which D3D9 ignores for shader draws, so it is just the stage number). For games whose shaders always feed the diffuse texture from one input UV set. -1 keeps the default behaviour.");
    RTX_OPTION("rtx", std::string, vertexCapturedTexcoordShaderNames, "", "Comma-separated vertex shader name prefixes (as in DXVK_SHADER_DUMP_PATH file names) whose draws use the vertex shader's output TEXCOORD0 instead of the input vertex texcoords, like rtx.useVertexCapturedTexcoords but per shader.");
    RTX_OPTION("rtx", std::string, ignorePixelShaderNames, "", "Comma-separated pixel shader name prefixes (as in DXVK_SHADER_DUMP_PATH file names, e.g. FS_2f8e5b0a) whose draw calls are ignored entirely, for draws that can't be singled out by texture hash.");
    RTX_OPTION("rtx", std::string, pixelShaderSkipTextures, "", "Comma-separated texture hashes (hex, e.g. 0xDE8E8A50A7E8B3CB) to skip when choosing the albedo for draws with a game pixel shader, where rtx.lightmapTextures does not apply. The next bound stage is used instead.");
    RTX_OPTION("rtx", std::string, uiVertexShaderNames, "", "Comma-separated vertex shader name prefixes (as in DXVK_SHADER_DUMP_PATH file names, e.g. VS_c086326a) that rtx.uiOrthoWvpConstantIndex applies to.");
    RTX_OPTION("rtx", bool, pixelShaderSkipLightmapTextures, false, "When choosing the albedo for draws with a game pixel shader, also skip textures listed in rtx.lightmapTextures (in addition to rtx.pixelShaderSkipTextures). For games whose pixel shaders bind caustic/lightmap layers at the stages before the real diffuse texture.");
    RTX_OPTION("rtx", std::string, rawVertexColorShaderNames, "", "Comma-separated vertex shader name prefixes (as in DXVK_SHADER_DUMP_PATH file names, e.g. VS_bd19d3ae) whose vertex colour is a real tint/fade rather than baked lighting: for their draws rtx.vertexColorIsBakedLighting is treated as false, so the colour is used unnormalised and at full strength (as Remix's own particle system does). For instanced particle shaders that compute a per-particle colour into oD0.");
    RTX_OPTION("rtx", bool, useWorldMatricesForShaders, true, "When enabled, Remix will utilize the world matrices being passed from the game via D3D9 fixed function API, even when running with shaders.  Sometimes games pass these matrices and they are useful, however for some games they are very unreliable, and should be filtered out.  If you're seeing precision related issues with shader vertex capture, try disabling this setting.");
    RTX_OPTION("rtx", bool, enableIndexBufferMemoization, true, "CPU performance optimization, should generally be enabled.  Will reduce main thread time by caching processIndexBuffer operations and reusing when possible, this will come at the expense of some CPU RAM.");
    RTX_OPTION("rtx", int32_t, vertexShaderCameraConstantIndex, -1, "When >= 0, and the game uses a vertex shader that computes a fused world-view-projection matrix internally (never calling SetTransform(D3DTS_PROJECTION, ...)), read a 4x4 matrix starting at this vertex shader float constant register and use it as the view-to-projection transform, with world/view set to identity. This is a workaround for games whose camera cannot otherwise be detected. Game-specific -- find the correct register via DXVK_SHADER_DUMP_PATH disassembly (look for the register feeding m4x4 oPos, v0, cN).");
    RTX_OPTION("rtx", std::string, terrainTintShaderNames, "", "Comma-separated vertex shader name prefixes of terrain draws whose pixel shader multiplies the detail albedo by a terrain-wide colour map that Remix cannot use (single-albedo materials). For these draws the colour map bound at rtx.terrainTintTextureStage is sampled on the CPU at each vertex input texcoord (rtx.terrainTintTexcoordIndex) and written as the vertex colour; list the same shaders in rtx.rawVertexColorShaderNames so it tints the albedo. AquaMark3: VS_3daab3ef.");
    RTX_OPTION("rtx", int32_t, terrainTintTextureStage, 2, "Texture stage of the terrain colour map for rtx.terrainTintShaderNames.");
    RTX_OPTION("rtx", int32_t, terrainTintTexcoordIndex, 0, "Input TEXCOORD usage index of the colour map UVs for rtx.terrainTintShaderNames.");
    RTX_OPTION("rtx", float, terrainTintScale, 1.0f, "Multiplier on the sampled terrain colour map (e.g. 1 / its average brightness to keep the overall brightness).");
    RTX_OPTION("rtx", int32_t, terrainLightmapTextureStage, -1, "Texture stage of a terrain-wide baked light map that shares the colour map's UVs (AquaMark3: 5). -1 = not read.");
    RTX_OPTION("rtx", float, terrainLightmapStrength, 0.0f, "How much of the baked terrain light goes into the terrain tint (0 = none, 1 = full). Needs rtx.terrainLightmapTextureStage.");
    RTX_OPTION("rtx", float, terrainLightmapScale, 1.0f, "Multiplier on the baked terrain light before it is applied to the terrain tint.");
    RTX_OPTION("rtx", std::string, terrainDumpPath, "", "Diagnostic: path prefix for dumping the decoded terrain light map and terrain vertices (position, normal, map UV).");
    RTX_OPTION("rtx", std::string, staticTerrainShaderName, "", "Session 14 (AquaMark3): vertex shader name prefix of the terrain draw. The game rebuilds that mesh every few frames as the camera moves (continuous LOD), so the ground shifts; inside rtx.staticTerrainHeightFile it is replaced by one fixed full-detail mesh.");
    RTX_OPTION("rtx", std::string, staticTerrainHeightFile, "", "Session 14: height map for rtx.staticTerrainShaderName: uint32 n, float spacing, then n*n float heights (row = y, column = x), covering 0..(n-1)*spacing in x and y.");
    RTX_OPTION("rtx", float, terrainDetailUvScale, 1.0f, "Session 14: scale on the ground detail UVs of rtx.terrainTintShaderNames draws (AquaMark3: 0.5, the visible layer repeats half as often as the one Remix picks).");
    RTX_OPTION("rtx", std::string, fadeAlphaShaderNames, "", "Session 14: vertex shader name prefixes of draws with a pixel shader whose vertex alpha fades them in over distance (AquaMark3 plants). The alpha is captured and multiplied with the texture alpha; the vertex colour is ignored.");
    RTX_OPTION("rtx", std::string, spritePullShaderNames, "", "Comma-separated vertex shader name prefixes of light-flare sprites (fused WVP at rtx.effectLightWvpConstantIndex) that the game draws on top of the object they belong to. They are moved towards the camera along the view ray (same position and size on screen) by rtx.spritePullDistance, so ray tracing does not hide them inside that object.");
    RTX_OPTION("rtx", float, spritePullDistance, 0.0f, "Distance in game units for rtx.spritePullShaderNames, at most half the distance to the camera.");
    RTX_OPTION("rtx", std::string, cameraFromWorldShaderNames, "", "Comma-separated vertex shader name prefixes of draws whose geometry is in world space (no object transform), e.g. AquaMark3's terrain shader VS_3daab3ef. With rtx.vertexShaderCameraConstantIndex set, the camera rotation and position are solved from these draws' fused world-view-projection rows each time they draw (game projection: x scale 1, y scale 1.3333, w = view z) and used for the vertex-shader camera workaround. Empty keeps the old particle/fern-constant camera.");
    RTX_OPTION("rtx", std::string, vertexShaderCameraShaderHashes, "", "Comma-separated list of DxvkShader::getHash() lookup hashes for the vertex shaders that rtx.vertexShaderCameraConstantIndex should apply to. Required when vertexShaderCameraConstantIndex is set -- without it the substitution is never applied. Leave vertexShaderCameraConstantIndex set and run once with this empty to log every distinct vertex shader hash seen (search the log for [RTX-CameraConst-Debug]); cross-reference each against DXVK_SHADER_DUMP_PATH disassembly for the exact camera pattern (e.g. \"m4x4 oPos, v0, cN\" at the configured constant index) before adding it here, since multiple shaders can share the same constant register for unrelated data.");
    RTX_OPTION("rtx", uint32_t, numGeometryProcessingThreads, 2, "The desired number of CPU threads to dedicate to geometry processing  Will be limited by the number of CPU cores.  There may be some advantage to lowering this number in games which are fairly simple and use a low number of draw calls per frame.  The default was determined by looking at a game with around 2000 draw calls per frame, and with a reasonably high average triangle count per draw.");

    // Copy of the parameters issued to D3D9 on DrawXXX
    struct DrawContext {
      D3DPRIMITIVETYPE PrimitiveType;
      INT              BaseVertexIndex;
      UINT             MinVertexIndex;
      UINT             NumVertices;
      UINT             StartIndex;
      UINT             PrimitiveCount;
      BOOL             Indexed;
    };
    static_assert(sizeof(DrawContext) == 28, "Please, recheck initializer usages if this changes.");

    /**
      * \brief: Initialize the D3D9 RTX interface
      */
    void Initialize();

    /**
      * \brief: Signal that an occlusion query has started for the current device
      */
    void BeginOcclusionQuery() {
      ++m_activeOcclusionQueries;
    }

    /**
      * \brief: Signal that an occlusion query has ended for the current device
      */
    void EndOcclusionQuery() {
      --m_activeOcclusionQueries;
      assert(m_activeOcclusionQueries >= 0);
    }

    /**
      * \brief: Signal that a parameter needs to be updated for RTX
      *
      * \param [in] flag: parameter that requires updating
      */
    void SetDirty(D3D9RtxFlag flag) {
      m_flags.set(flag);
    }

    /**
      * \brief: Signal that a transform has updated
      *
      * \param [in] idx: index of transform
      */
    void SetTransformDirty(const uint32_t transformIdx) {
      if (transformIdx > GetTransformIndex(D3DTS_WORLD)) {
        m_maxBone = std::max(m_maxBone, transformIdx - GetTransformIndex(D3DTS_WORLD));
      }
    }

    /**
      * \brief: This function is responsible for preparing the geometry for rendering in Direct3D 9.
      *
      * \param [in] indexed: A boolean value indicating whether or not the geometry to be rendered is indexed.
      * \param [in] state : An object of type Direct3DState9 that contains the current state of the Direct3D pipeline.
      * \param [in] context : An object of type Draw that contains the context for the draw call.
      *
      * Returns false if this drawcall should be removed from further processing, returns true otherwise.
      */
    PrepareDrawFlags PrepareDrawGeometryForRT(const bool indexed, const DrawContext& context);

    /**
      * \brief: This function is responsible for preparing the geometry for rendering in Direct3D 9 
      *         when the vertex and index data is packed into a single buffer: ||VERTICES|INDICES||
      * 
      * \param [in] indexed: A boolean value indicating whether or not the geometry to be rendered is indexed.
      * \param [in] buffer : An object of type D3D9BufferSlice that contains the packed vertex and index data.
      * \param [in] indexFormat : The format of the indices in the buffer.
      * \param [in] indexOffset : The offset of the index data in bytes
      * \param [in] indexSize : The size of the index data in bytes.
      * \param [in] vertexSize : The size of the vertex data in bytes.
      * \param [in] vertexStride : The stride of the vertex data in bytes.
      * \param [in] drawContext : An object of type Draw that contains the context for the draw call.
      *
      * Returns false if this drawcall should be removed from further processing, returns true otherwise.
      */
    PrepareDrawFlags PrepareDrawUPGeometryForRT(const bool indexed,
                                                const D3D9BufferSlice& buffer,
                                                const D3DFORMAT indexFormat,
                                                const uint32_t indexSize,
                                                const uint32_t indexOffset,
                                                const uint32_t vertexSize,
                                                const uint32_t vertexStride,
                                                const DrawContext& context);

    /**
      * \brief: Sends the pending drawcall geometry/state for raytracing, if nothing pending, does nothing.
      *
      * \param [in] drawContext : An object of type Draw that contains the context for the draw call.
      */
    void CommitGeometryToRT(const DrawContext& drawContext);

    /**
      * \brief: Signal that a swapchain has been resized or reconfigured.
      * 
      * \param [in] presentationParameters: A reference to the D3D present params.
      */
    void ResetSwapChain(const D3DPRESENT_PARAMETERS& presentationParameters);

    /**
      * \brief: Signal that we've reached the end of the frame.
      */
    void EndFrame(const Rc<DxvkImage>& targetImage, bool callInjectRtx = true);

    /**
      * \brief: Signal that we're about to present the image.
      */
    void OnPresent(const Rc<DxvkImage>& targetImage);

    /**
      * \brief: Increments the Reflex frame ID. Should be called after presentation and only after every Reflex related marker
      * call for the current frame (this typically means other threads running in parallel will need to cache this value from the
      * frame they were dispatched on).
      */
    void IncrementReflexFrameId() {
      ++m_reflexFrameId;
    }

    /**
      * \brief: Gets the Reflex frame ID for the current frame on the main thread. This is incremented after each present.
      * Only intended for use with Reflex, other methods for getting a frame ID exist which may make more sense for other systems.
      */
    uint64_t GetReflexFrameId() const {
      return m_reflexFrameId;
    }

  private: 
    // Reused fixed-size blocks: once allocated, a block is never reallocated, so background
    // skinning can keep raw Matrix4* into a prior copy. m_blocks can grow, but the heap
    // Block objects and their `m_matrices` array storage stay pinned. The write cursor
    // rewinds each frame; old blocks are retained to avoid per-frame allocs.
    struct SkinningMatrixPool {
      static constexpr size_t kMatricesPerBlock = 256 * 256;
      struct Block {
        std::array<Matrix4, kMatricesPerBlock> m_matrices;
      };
      std::vector<std::unique_ptr<Block>> m_blocks;
      size_t m_blockIndex = 0;          // which block the next write will use
      size_t m_nextIndexInBlock = 0;    // next free slot in m_blocks[m_blockIndex]

      void clear();
      const Matrix4* stageBones(const Matrix4* source, size_t matrixCount);
    } m_stagedBones;

    inline static const uint32_t kMaxConcurrentDraws = 6 * 1024; // some games issuing >3000 draw calls per frame...  account for some consumer thread lag with x2
    using GeometryProcessor = WorkerThreadPool<kMaxConcurrentDraws>;
    const std::unique_ptr<GeometryProcessor> m_pGeometryWorkers;
    AtomicQueue<DrawCallState, kMaxConcurrentDraws> m_drawCallStateQueue;

    DrawCallState m_activeDrawCallState;
    float m_spritePullScale = 1.0f; // session 14: view-space scale for rtx.spritePullShaderNames

    RtxStagingDataAlloc m_rtStagingData;
    D3D9DeviceEx* m_parent;

    std::optional<D3DPRESENT_PARAMETERS> m_activePresentParams;

    D3D9RtxFlags m_flags = 0xFFFFffff;

    uint32_t m_drawCallID = 0;
    // Note: A frame identifier the the main thread holds on to passed down into thread invocations such that
    // Reflex markers have a consistent ID despite executing in parallel (as typical methods of getting a frame ID
    // in DXVK depend on say when the submit thread's present happens which is unpredictable).
    uint64_t m_reflexFrameId = 0;

    uint32_t m_maxBone = 0;

    const bool m_enableDrawCallConversion;
    bool m_rtxInjectTriggered = false;
    bool m_forceGeometryCopy = false;
    bool m_staticTerrainPending = false;
    DWORD m_texcoordIndex = 0;

    int m_activeOcclusionQueries = 0;

    Rc<DxvkBuffer> m_vsVertexCaptureData;

    fast_unordered_cache<Rc<DxvkSampler>> m_samplerCache;

    // NOTE: to avoid calculating matrix inverse,
    //       m_seenCameraPositions doesn't contain the actual positions,
    //       but only relative values, see USE_TRUE_CAMERA_POSITION_FOR_COMPARISON
    std::vector<Vector3> m_seenCameraPositions;
    std::vector<Vector3> m_seenCameraPositionsPrev;

    struct IndexContext {
      VkIndexType indexType = VK_INDEX_TYPE_NONE_KHR;
      D3D9CommonBuffer* ibo = nullptr;
      DxvkBufferSliceHandle indexBuffer;
    };

    struct VertexContext {
      uint32_t stride = 0;
      uint32_t offset = 0;
      DxvkBufferSlice buffer;
      DxvkBufferSliceHandle mappedSlice;
      D3D9CommonBuffer* pVBO = nullptr;
      bool canUseBuffer;
    };

    static bool isPrimitiveSupported(const D3DPRIMITIVETYPE PrimitiveType) {
      return (PrimitiveType == D3DPT_TRIANGLELIST || PrimitiveType == D3DPT_TRIANGLEFAN || PrimitiveType == D3DPT_TRIANGLESTRIP);
    }

    const Direct3DState9& d3d9State() const;

    template<typename T>
    static void copyIndices(const uint32_t indexCount, T*& pIndicesDst, T* pIndices, uint32_t& minIndex, uint32_t& maxIndex);

    template<typename T>
    DxvkBufferSlice processIndexBuffer(const uint32_t indexCount, const uint32_t startIndex, const IndexContext& indexCtx, uint32_t& minIndex, uint32_t& maxIndex);

    void prepareVertexCapture(const int vertexIndexOffset);

    void applyTerrainTint(const VertexContext vertexContext[caps::MaxStreams], int vertexIndexOffset, RasterGeometry& geoData);
    bool filterStaticTerrain(const VertexContext vertexContext[caps::MaxStreams], int vertexIndexOffset, RasterGeometry& geoData);
    void submitStaticTerrain();
    void processVertices(const VertexContext vertexContext[caps::MaxStreams], int vertexIndexOffset, RasterGeometry& geoData);

    bool processRenderState();

    template<bool FixedFunction>
    bool processTextures();

    PrepareDrawFlags internalPrepareDraw(const IndexContext& indexContext, const VertexContext vertexContext[caps::MaxStreams], const DrawContext& drawContext);

    void triggerInjectRTX();


    struct DrawCallType {
      RtxGeometryStatus status;
      bool triggerRtxInjection;
    };
    DrawCallType makeDrawCallType(const DrawContext& drawContext);

    bool checkBoundTextureCategory(const fast_unordered_set& textureCategory) const;

    bool isRenderingUI();

    Future<SkinningData> processSkinning(const RasterGeometry& geoData);

    Future<AxisAlignedBoundingBox> computeAxisAlignedBoundingBox(const RasterGeometry& geoData);

    Future<GeometryHashes> computeHash(const RasterGeometry& geoData, const uint32_t maxIndexValue);

    void submitActiveDrawCallState();
  };
}
