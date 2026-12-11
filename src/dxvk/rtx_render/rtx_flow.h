/*
* Session 14 (AquaMark3): NVIDIA Flow 2 smoke simulation inside Remix (step 2 of docs/flow2-feasibility.md).
* Flow runs on its own Vulkan device (first discrete GPU), one fixed 1/60 s step per rendered game frame, so a benchmark run
* gives the same smoke every time. The smoke density comes back as NanoVDB bytes and is copied into a Remix storage buffer,
* ready to be ray-marched in the composite pass (step 4).
*/
#pragma once
#include <unordered_map>
#include <cstdlib>

#include "../dxvk_buffer.h"
#include "rtx_option.h"
#include "../../util/util_fast_cache.h"

#include <map>
#include <mutex>
#include <vector>

namespace dxvk {
  class RtxContext;
  struct RtxFlowState;

  // One particle of the game's smoke shader (VS_bd19d3ae), handed over from the D3D9 side
  struct FlowParticle {
    float x, y, z;
    float size;      // c17.z
    float alpha;     // decoded from c17.y
    uint32_t fire;   // 1 = additive (fire), 0 = alpha blended (smoke)
  };

  class RtxFlow {
  public:
    RTX_OPTION("rtx.flow", bool, enable, false, "Session 14 (AquaMark3): run the NVIDIA Flow 2 smoke simulation (nvflow_rtx.dll / nvflowext_rtx.dll next to d3d9.dll), one step per frame.");
    RTX_OPTION("rtx.flow", float, cellSize, 2.0f, "Size of one simulation cell in world units.");
    RTX_OPTION("rtx.flow", int, testEmitterFrame, -1, "Frame (log frame id) at which a test explosion is placed in front of the camera; -1 = no test explosion.");
    RTX_OPTION("rtx.flow", float, testEmitterDistance, 250.0f, "Distance in front of the camera for the test explosion.");
    RTX_OPTION("rtx.flow", float, testEmitterRadius, 25.0f, "Radius of the test explosion's burst sphere.");
    RTX_OPTION("rtx.flow", int, testEmitterPeriod, 480, "The test explosion bursts again every this many frames.");
    RTX_OPTION("rtx.flow", int, testEmitterBurstFrames, 18, "Length of one burst in frames.");
    RTX_OPTION("rtx.flow", float, buoyancyPerTemp, 0.4f, "How strongly hot gas rises (Flow's default is 2).");
    RTX_OPTION("rtx.flow", float, smokeFade, 0.15f, "How fast smoke fades (Flow's default is 0.65).");
    RTX_OPTION("rtx.flow", float, velocityDamping, 0.15f, "Drag on the motion (water).");
    RTX_OPTION("rtx.flow", float, vorticity, 1.2f, "Strength of the swirl (Flow's default is 0.6).");
    RTX_OPTION("rtx.flow", float, smokeDensity, 0.05f, "Drawing: light blocked per world unit by smoke of density 1.");
    RTX_OPTION("rtx.flow", Vector3, smokeColor, Vector3(0.55f, 0.57f, 0.50f), "Drawing: colour of fully sunlit smoke (same scale as the mist colour).");
    RTX_OPTION("rtx.flow", float, smokeShade, 0.35f, "Drawing: brightness of smoke that the sun does not reach, relative to sunlit smoke.");
    RTX_OPTION("rtx.flow", float, smokeShadow, 1.0f, "Drawing: strength of the smoke's shadow on itself (sun side bright, far side dark).");
    RTX_OPTION("rtx.flow", float, smokeThreshold, 0.0f, "Drawing: smoke thinner than this (simulation units) counts as nothing, thicker smoke proportionally more; removes the thin veil, gives clumps an edge.");
    RTX_OPTION("rtx.flow", float, smokeDetail, 0.0f, "Drawing: strength of the moving detail noise (0-1) that adds curls smaller than a simulation cell.");
    RTX_OPTION("rtx.flow", float, smokeDetailScale, 6.0f, "Drawing: size of the detail noise in world units.");
    RTX_OPTION("rtx.flow", float, smokeForward, 0.0f, "Drawing: forward scattering (0-1): smoke glows when the sun is behind it.");
    RTX_OPTION("rtx.flow", float, smokeAmbientOcclusion, 0.0f, "Drawing: dense smoke shades the light from above (the water surface) for the smoke below it.");
    RTX_OPTION("rtx.flow", bool, fireEnable, false, "Draw Flow's hot gas as fire (exports the temperature grid as well).");
    RTX_OPTION("rtx.flow", bool, hideGameFire, false, "With fireEnable: do not draw the game's fire particles (additive VS_bd19d3ae). Note: their light on the scene (rtx.fireLight*) goes as well.");
    RTX_OPTION("rtx.flow", float, fireIntensity, 1.0f, "Drawing: brightness of Flow fire.");
    RTX_OPTION("rtx.flow", float, fireStart, 0.5f, "Drawing: temperature at which gas starts to glow.");
    RTX_OPTION("rtx.flow", float, fireFull, 2.0f, "Drawing: temperature of the hottest (yellow-white) fire.");
    RTX_OPTION("rtx.flow", float, fireSmokeGlow, 0.0f, "Drawing: warm smoke is lit orange from inside by the fire (radiance at full temperature).");
    RTX_OPTION("rtx.flow", float, smokeStepSize, 2.0f, "Drawing: step length of the ray march in world units.");
    RTX_OPTION("rtx.flow", bool, gameEmitters, true, "Start Flow smoke where the game draws its smoke and fire particles (VS_bd19d3ae).");
    RTX_OPTION("rtx.flow", std::string, showGameSmokeFrames, "", "With hideGameSmoke: frame ranges (log frame ids, e.g. 5114-5214,5494-5654) in which the game's own smoke is drawn anyway, on top of Flow (scenes with thick grey clouds).");
    RTX_OPTION("rtx.flow", bool, hideGameSmoke, false, "Do not draw the game's own smoke particles (alpha blended VS_bd19d3ae); fire particles stay.");
    RTX_OPTION("rtx.flow", float, emitterRadiusScale, 0.6f, "Radius of a particle's emitter sphere relative to the particle size (c17.z).");
    RTX_OPTION("rtx.flow", float, emitterSpreadScale, 1.0f, "How much of a group's spread is added to its emitter radius (lower = narrower sources, smoke starts small and widens).");
    RTX_OPTION("rtx.flow", float, emitSmoke, 1.0f, "Smoke density a smoke particle of full opacity sets in its sphere.");
    RTX_OPTION("rtx.flow", float, emitFireSmoke, 0.3f, "Smoke density a fire particle of full opacity sets in its sphere.");
    RTX_OPTION("rtx.flow", float, emitTemperature, 2.0f, "Temperature a fire particle of full opacity sets in its sphere (makes it rise).");
    RTX_OPTION("rtx.flow", float, emitDivergence, 4.0f, "Outward push of a fire particle of full opacity.");
    RTX_OPTION("rtx.flow", float, emitSmokeTemperature, 0.0f, "Temperature a smoke particle of full opacity sets (warm smoke rises slowly).");
    RTX_OPTION("rtx.flow", float, emitSmokeDivergence, 0.0f, "Outward push of a smoke particle of full opacity.");
    RTX_OPTION("rtx.flow", float, emitSmokeCoupleRate, 4.0f, "How fast a smoke emitter pulls its sphere towards its values (per second); low = it only seeds smoke and lets the flow carry it away.");
    RTX_OPTION("rtx.flow", float, vorticitySmoke, 0.0f, "Extra swirl where there is smoke (Flow's vorticity smokeMask).");
    RTX_OPTION("rtx.flow", float, vorticityConstant, 0.0f, "Swirl everywhere, independent of speed (Flow's vorticity constantMask).");
    RTX_OPTION("rtx.flow", float, emitCoupleRate, 4.0f, "How fast an emitter pulls its sphere towards its values (per second).");
    RTX_OPTION("rtx.flow", int, emitBurstFrames, 0, "Follow each particle from frame to frame; only particles younger than this many frames emit (0 = all particles emit every frame).");
    RTX_OPTION("rtx.flow", float, emitOldCoupleRate, 0.0f, "With emitBurstFrames: older particles keep topping up their smoke at this gentle rate (per second; 0 = they do not emit), so a cloud stays dense where the game has one.");
    RTX_OPTION("rtx.flow", float, emitVelocityScale, 0.0f, "A followed particle passes this fraction of its own speed to the smoke.");
    RTX_OPTION("rtx.flow", float, clusterSize, 12.0f, "Particles within the same block of this size (world units) are combined into one emitter; 0 = one emitter per particle.");
    RTX_OPTION("rtx.flow", int, maxEmitters, 256, "At most this many particle emitters per frame.");
    RTX_OPTION("rtx.flow", int, logInterval, 60, "Write an [RTX-Flow] log line every this many frames; 0 = off.");

    static RtxFlow& get();

    // Call once per rendered frame, before the frame's ray tracing.
    void update(RtxContext* ctx, uint64_t reflexFrameId);

    // Called on the D3D9 side for each particle of the game's smoke shader, with the frame id it belongs to
    void submitParticle(uint64_t reflexFrameId, const FlowParticle& particle);

    // NanoVDB grid of the smoke density (bytes), or null when there is none yet.
    const Rc<DxvkBuffer>& smokeBuffer() const { return m_smokeBuffer; }
    uint64_t smokeBytes() const { return m_smokeBytes; }
    uint64_t temperatureOffset() const { return m_temperatureOffset; }
    uint64_t temperatureBytes() const { return m_temperatureBytes; }
    // Buffer for the composite pass: the smoke, or a small empty buffer when there is none
    Rc<DxvkBuffer> bindingBuffer(DxvkDevice* device);

  private:
    bool init();

    RtxFlowState* m_state = nullptr;
    bool m_failed = false;
    uint64_t m_step = 0;
    bool m_hasEmitter = false;
    float m_emitterPos[3] = { 0.f, 0.f, 0.f };
    Rc<DxvkBuffer> m_smokeBuffer;
    Rc<DxvkBuffer> m_emptyBuffer;
    std::mutex m_particleMutex;
    std::map<uint64_t, std::vector<FlowParticle>> m_particles;
    uint64_t m_lastParticleCount = 0;
    uint64_t m_lastClusterCount = 0;
    struct TrackedParticle { float x, y, z, size; uint32_t fire; uint32_t age; float vx, vy, vz; };
    std::vector<TrackedParticle> m_previous;
    uint64_t m_lastYoung = 0;
    float m_particleMin[3] = { 0.f, 0.f, 0.f };
    float m_particleMax[3] = { 0.f, 0.f, 0.f };
    uint64_t m_missedFrames = 0;
    uint64_t m_smokeBytes = 0;
    uint64_t m_temperatureOffset = 0;
    uint64_t m_temperatureBytes = 0;
  };
  // Session 14 (AquaMark3): the game's bubbles (rtx.bubbles.*) are drawn as small ray-traced spheres in the composite pass.
  // The D3D9 side hands over each bubble particle with its frame id; the render thread takes the frame it renders.
  struct BubbleParticle {
    float x, y, z;
    float radius;
    float alpha;
  };

  // Session 14 (AquaMark3), run 192: laser bolts and weapon/engine flares light the scene like fire sprites
  // (same VS_bd19d3ae particle layout and fire-light groups), but with their own colour per texture.
  class RtxBeamLights {
  public:
    RTX_OPTION("rtx.beamLights", std::string, textures, "", "Particle textures that cast coloured light: '0xHASH=r,g,b;0xHASH=r,g,b'. Takes precedence over rtx.fireTextures.");
    RTX_OPTION("rtx.beamLights", float, drawRadiance, 30.0f, "Run 193: radiance of the light at the centre of a listed draw that is not a VS_bd19d3ae particle batch (single quads, crossed-quad bolts).");
    RTX_OPTION("rtx.beamLights", float, intensity, 0.0f, "Light radiance per squared world unit of sprite (like rtx.fireLightIntensity). 0 = off.");

    static bool lookup(uint64_t hash, Vector3& color) {
      static std::string sParsed;
      static std::unordered_map<uint64_t, Vector3> sMap;
      const std::string& s = textures();
      if (s != sParsed) {
        sParsed = s;
        sMap.clear();
        size_t start = 0;
        while (start < s.size()) {
          size_t end = s.find(';', start);
          if (end == std::string::npos) end = s.size();
          const std::string item = s.substr(start, end - start);
          const size_t eq = item.find('=');
          if (eq != std::string::npos) {
            const uint64_t h = std::strtoull(item.c_str(), nullptr, 16);
            float c[3] = { 1.f, 1.f, 1.f };
            const char* q = item.c_str() + eq + 1;
            for (int k = 0; k < 3 && *q; k++) {
              char* e = nullptr;
              c[k] = std::strtof(q, &e);
              q = (e && *e == ',') ? e + 1 : (e ? e : q);
            }
            sMap[h] = Vector3(c[0], c[1], c[2]);
          }
          start = end + 1;
        }
      }
      const auto it = sMap.find(hash);
      if (it == sMap.end()) return false;
      color = it->second;
      return true;
    }
  };

  class RtxBubbles {
  public:
    RTX_OPTION("rtx.bubbles", bool, enable, false, "Session 14 (AquaMark3): draw the game's bubble particles as small ray-traced spheres in the composite pass (mist at their own distance).");
    RTX_OPTION("rtx.bubbles", fast_unordered_set, textures, {}, "Textures of the game's bubble particles (VS_bd19d3ae) that are drawn as spheres instead.");
    RTX_OPTION("rtx.bubbles", bool, hideGameBubbles, true, "Do not draw the game's bubble sprites (they also stop feeding Flow).");
    RTX_OPTION("rtx.bubbles", float, sizeScale, 0.7f, "Radius of a particle's bubble cluster relative to the particle size (c17.z).");
    RTX_OPTION("rtx.bubbles", int, clusterCount, 6, "Small bubbles per particle (the game's sprite shows a cluster of bubbles).");
    RTX_OPTION("rtx.bubbles", float, subSize, 0.16f, "Radius of one small bubble relative to the cluster radius (varies 0.6-1.3x per bubble).");
    RTX_OPTION("rtx.bubbles", float, spread, 1.0f, "How far the small bubbles spread inside the cluster (fraction of the cluster radius).");
    RTX_OPTION("rtx.bubbles", Vector3, color, Vector3(1.0f, 1.0f, 1.0f), "Colour of the light a bubble reflects (same scale as the mist colour).");
    RTX_OPTION("rtx.bubbles", float, rim, 2.0f, "Brightness of the bright rim at the edge of a bubble.");
    RTX_OPTION("rtx.bubbles", float, highlight, 8.0f, "Brightness of the glint of the sun and the water surface.");
    RTX_OPTION("rtx.bubbles", float, opacity, 0.15f, "How much a bubble dims what lies behind it (mostly at the rim).");

    RTX_OPTION("rtx.bubbles", float, refraction, 0.8f, "How much of a bubble's inside shows the picture behind it bent like an air bubble in water (0 = plain transparent).");

    static constexpr uint32_t kMaxBubbles = 512;

    // D3D9 side
    static void submit(uint64_t frame, const BubbleParticle& bubble) {
      std::lock_guard<std::mutex> lock(s_mutex);
      std::vector<BubbleParticle>& list = s_frames[frame];
      if (list.size() < kMaxBubbles) {
        list.push_back(bubble);
      } else {
        s_dropped++;
      }
    }

    // Render thread, once per frame: take this frame's bubbles, drop older frames
    static void takeFrame(uint64_t frame) {
      std::lock_guard<std::mutex> lock(s_mutex);
      s_current.clear();
      s_lastDropped = s_dropped;
      s_dropped = 0;
      auto it = s_frames.find(frame);
      if (it != s_frames.end()) {
        s_current = it->second;
      }
      s_frames.erase(s_frames.begin(), s_frames.upper_bound(frame));
    }

    static const std::vector<BubbleParticle>& current() { return s_current; }
    static uint64_t lastDropped() { return s_lastDropped; }

  private:
    static inline std::mutex s_mutex;
    static inline std::map<uint64_t, std::vector<BubbleParticle>> s_frames;
    static inline std::vector<BubbleParticle> s_current;
    static inline uint64_t s_dropped = 0;
    static inline uint64_t s_lastDropped = 0;
  };
}
