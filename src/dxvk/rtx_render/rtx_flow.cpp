/*
* Session 14 (AquaMark3): NVIDIA Flow 2 smoke simulation inside Remix. See rtx_flow.h.
* Based on Flow's own StandaloneTest.cpp (BSD 3-Clause, NVIDIA).
*/
#include "rtx_flow.h"
#include "rtx_context.h"
#include "rtx_scene_manager.h"
#include "rtx_camera.h"

#include <chrono>
#include <cstdarg>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <unordered_map>
#include <string>

#include "NvFlowLoader.h"

namespace dxvk {

  struct RtxFlowState {
    NvFlowLoader loader = {};
    NvFlowContextInterface contextInterface = {};
    NvFlowDeviceManager* deviceManager = nullptr;
    NvFlowDevice* device = nullptr;
    NvFlowDeviceQueue* deviceQueue = nullptr;
    NvFlowGrid* grid = nullptr;
    NvFlowGridParamsNamed* gridParamsNamed = nullptr;
    NvFlowGridParams* gridParams = nullptr;

    // parameter storage: must stay put while Flow uses it (we wait for every step, so one copy is enough)
    NvFlowGridSimulateLayerParams simulate = NvFlowGridSimulateLayerParams_default;
    std::vector<NvFlowEmitterSphereParams> spheres;
    std::vector<NvFlowEmitterSphereParams*> spherePtrs;
    NvFlowGridSimulateLayerParams* pSimulate = &simulate;
    NvFlowDatabaseTypeSnapshot types[2] = {};
    NvFlowUint64 version = 1;
  };

  static void flowLog(NvFlowLogLevel level, const char* format, ...) {
    char buf[512];
    va_list args;
    va_start(args, format);
    vsnprintf(buf, sizeof(buf), format, args);
    va_end(args);
    if (level == eNvFlowLogLevel_error) {
      Logger::err(str::format("[RTX-Flow] Flow: ", buf));
    } else {
      Logger::info(str::format("[RTX-Flow] Flow: ", buf));
    }
  }

  static void flowLoaderError(const char* str, void*) {
    Logger::err(str::format("[RTX-Flow] could not load Flow: ", str));
  }

  // folder of our own d3d9.dll: the Flow DLLs sit next to it
  static std::string ownFolder() {
    HMODULE module = nullptr;
    GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCSTR>(&ownFolder), &module);
    char path[MAX_PATH] = {};
    GetModuleFileNameA(module, path, MAX_PATH);
    std::string s(path);
    const size_t slash = s.find_last_of("\\/");
    return slash == std::string::npos ? std::string() : s.substr(0, slash + 1);
  }

  Rc<DxvkBuffer> RtxFlow::bindingBuffer(DxvkDevice* device) {
    if (m_smokeBuffer != nullptr && m_smokeBytes > 0) {
      return m_smokeBuffer;
    }
    if (m_emptyBuffer == nullptr) {
      DxvkBufferCreateInfo info;
      info.size = 256;
      info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      info.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      info.access = VK_ACCESS_SHADER_READ_BIT;
      m_emptyBuffer = device->createBuffer(info, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                           DxvkMemoryStats::Category::RTXBuffer, "Flow smoke (empty)");
      std::memset(m_emptyBuffer->mapPtr(0), 0, 256);
    }
    return m_emptyBuffer;
  }

  RtxFlow& RtxFlow::get() {
    static RtxFlow flow;
    return flow;
  }

  bool RtxFlow::init() {
    const std::string folder = ownFolder();
    const std::string nvflow = folder + "nvflow_rtx.dll";
    const std::string nvflowext = folder + "nvflowext_rtx.dll";

    auto s = new RtxFlowState();
    NvFlowLoaderInitDeviceAPICustom(&s->loader, flowLoaderError, nullptr, eNvFlowContextApi_vulkan,
                                    nvflow.c_str(), "", nvflowext.c_str(), "");
    if (!s->loader.module_nvflow || !s->loader.module_nvflowext) {
      Logger::err(str::format("[RTX-Flow] Flow DLLs not found in ", folder));
      delete s;
      return false;
    }

    s->deviceManager = s->loader.deviceInterface.createDeviceManager(NV_FLOW_FALSE, nullptr, 0u);
    NvFlowDeviceDesc deviceDesc = {};
    deviceDesc.deviceIndex = 0u;    // our Flow build takes the first discrete GPU for 0
    deviceDesc.enableExternalUsage = NV_FLOW_FALSE;
    deviceDesc.logPrint = flowLog;
    s->device = s->deviceManager ? s->loader.deviceInterface.createDevice(s->deviceManager, &deviceDesc) : nullptr;
    if (!s->device) {
      Logger::err("[RTX-Flow] Flow could not create its Vulkan device");
      delete s;
      return false;
    }
    s->deviceQueue = s->loader.deviceInterface.getDeviceQueue(s->device);
    NvFlowContextInterface_duplicate(&s->contextInterface, s->loader.deviceInterface.getContextInterface(s->deviceQueue));
    NvFlowContext* context = s->loader.deviceInterface.getContext(s->deviceQueue);

    NvFlowGridDesc gridDesc = NvFlowGridDesc_default;
    s->grid = s->loader.gridInterface.createGrid(&s->contextInterface, context, s->loader.opList_orig, s->loader.extOpList_orig, &gridDesc);
    s->gridParamsNamed = s->loader.gridParamsInterface.createGridParamsNamed("am3Flow");
    s->gridParams = s->loader.gridParamsInterface.mapGridParamsNamed(s->gridParamsNamed);
    if (!s->grid || !s->gridParams) {
      Logger::err("[RTX-Flow] Flow could not create its grid");
      delete s;
      return false;
    }

    m_state = s;
    Logger::info(str::format("[RTX-Flow] Flow loaded from ", folder));
    return true;
  }

  void RtxFlow::submitParticle(uint64_t reflexFrameId, const FlowParticle& particle) {
    std::lock_guard<std::mutex> lock(m_particleMutex);
    auto& list = m_particles[reflexFrameId];
    if (list.size() < 16384) {
      list.push_back(particle);
    }
    while (m_particles.size() > 16) {
      m_particles.erase(m_particles.begin());
    }
  }

  void RtxFlow::update(RtxContext* ctx, uint64_t reflexFrameId) {
    if (!enable() || m_failed) {
      return;
    }
    if (!m_state && !init()) {
      m_failed = true;
      return;
    }
    RtxFlowState* s = m_state;
    const auto t0 = std::chrono::high_resolution_clock::now();
    const int64_t frame = (int64_t) ctx->getDevice()->getCurrentFrameId();

    // test explosion: placed once in front of the camera, then fixed in the world
    if (!m_hasEmitter && testEmitterFrame() >= 0 && frame >= testEmitterFrame()) {
      const RtCamera& camera = ctx->getSceneManager().getCamera();
      const Vector3 p = camera.getPosition(false);
      const Vector3 d = camera.getDirection(false);
      const float dist = testEmitterDistance();
      m_emitterPos[0] = p.x + d.x * dist;
      m_emitterPos[1] = p.y + d.y * dist;
      m_emitterPos[2] = p.z + d.z * dist;
      m_hasEmitter = true;
      Logger::info(str::format("[RTX-Flow] test explosion at ", m_emitterPos[0], ",", m_emitterPos[1], ",", m_emitterPos[2], " frame=", frame));
    }
    bool burst = false;
    if (m_hasEmitter) {
      const int64_t period = std::max(testEmitterPeriod(), 1);
      burst = ((frame - testEmitterFrame()) % period) < testEmitterBurstFrames();
    }

    // parameters for this step
    NvFlowGridSimulateLayerParams& sim = s->simulate;
    sim.densityCellSize = std::max(cellSize(), 0.05f);
    sim.stepsPerSecond = 60.f;
    sim.maxStepsPerSimulate = 1u;
    sim.enableVariableTimeStep = NV_FLOW_FALSE;
    sim.advection.buoyancyPerTemp = buoyancyPerTemp();
    sim.advection.coolingRate = 2.5f;
    sim.advection.divergencePerBurn = 2.f;
    sim.advection.velocity.damping = velocityDamping();
    sim.advection.smoke.fade = smokeFade();
    sim.vorticity.forceScale = vorticity();
    sim.vorticity.smokeMask = vorticitySmoke();
    sim.vorticity.constantMask = vorticityConstant();
    sim.nanoVdbExport.enabled = NV_FLOW_TRUE;
    sim.nanoVdbExport.readbackEnabled = NV_FLOW_TRUE;
    sim.nanoVdbExport.temperatureEnabled = (fireEnable() || fireSmokeGlow() > 0.f) ? NV_FLOW_TRUE : NV_FLOW_FALSE;

    // emitters: the game's particles of this frame (matched by frame id, so every run gets the same smoke), plus the test explosion
    std::vector<FlowParticle> particles;
    {
      std::lock_guard<std::mutex> lock(m_particleMutex);
      auto it = m_particles.find(reflexFrameId);
      if (it != m_particles.end()) {
        particles.swap(it->second);
      } else if (gameEmitters()) {
        m_missedFrames++;
      }
      while (!m_particles.empty() && m_particles.begin()->first <= reflexFrameId) {
        m_particles.erase(m_particles.begin());
      }
    }
    m_lastParticleCount = particles.size();
    if (!particles.empty()) {
      for (int k = 0; k < 3; k++) { m_particleMin[k] = 1e30f; m_particleMax[k] = -1e30f; }
      for (const FlowParticle& pt : particles) {
        if (!std::isfinite(pt.x)) continue;
        const float v[3] = { pt.x, pt.y, pt.z };
        for (int k = 0; k < 3; k++) { m_particleMin[k] = std::min(m_particleMin[k], v[k]); m_particleMax[k] = std::max(m_particleMax[k], v[k]); }
      }
    }

    // Follow particles from frame to frame: nearest particle of the same kind in the previous frame (greedy, in draw order, so
    // deterministic). Gives each particle an age and a speed. With emitBurstFrames > 0 only young particles emit: the game says
    // where and when smoke starts, Flow decides how it moves.
    std::vector<TrackedParticle> tracked;
    tracked.reserve(particles.size());
    {
      const float cell = 16.f;
      auto key = [cell](float x, float y, float z) {
        return (uint64_t(int64_t(std::floor(x / cell)) & 0xFFFFF) << 40) | (uint64_t(int64_t(std::floor(y / cell)) & 0xFFFFF) << 20) | uint64_t(int64_t(std::floor(z / cell)) & 0xFFFFF);
      };
      std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
      for (uint32_t i = 0; i < m_previous.size(); i++) {
        grid[key(m_previous[i].x, m_previous[i].y, m_previous[i].z)].push_back(i);
      }
      std::vector<uint8_t> taken(m_previous.size(), 0);
      for (const FlowParticle& pt : particles) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
          continue;
        }
        TrackedParticle t{ pt.x, pt.y, pt.z, pt.size, pt.fire, 0u, 0.f, 0.f, 0.f };
        const float maxDist = std::min(std::max(0.5f * pt.size, 6.f), cell);
        float best = maxDist * maxDist;
        int64_t bestIdx = -1;
        for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) for (int dz = -1; dz <= 1; dz++) {
          auto it = grid.find(key(pt.x + dx * cell, pt.y + dy * cell, pt.z + dz * cell));
          if (it == grid.end()) continue;
          for (uint32_t idx : it->second) {
            const TrackedParticle& p = m_previous[idx];
            if (taken[idx] || p.fire != pt.fire) continue;
            // puffs grow as they age: a puff can only continue one that was not bigger, so a new small puff next to an older,
            // bigger one (a chimney) counts as new instead of taking over its age
            if (p.size > pt.size * 1.02f + 0.01f) continue;
            const float d = (p.x - pt.x) * (p.x - pt.x) + (p.y - pt.y) * (p.y - pt.y) + (p.z - pt.z) * (p.z - pt.z);
            if (d < best || (d == best && int64_t(idx) < bestIdx)) { best = d; bestIdx = idx; }
          }
        }
        if (bestIdx >= 0) {
          const TrackedParticle& p = m_previous[size_t(bestIdx)];
          taken[size_t(bestIdx)] = 1;
          t.age = std::min(p.age + 1u, 100000u);
          t.vx = (pt.x - p.x) * 60.f;
          t.vy = (pt.y - p.y) * 60.f;
          t.vz = (pt.z - p.z) * 60.f;
        }
        tracked.push_back(t);
      }
    }
    m_previous = tracked;
    const int burstFrames = emitBurstFrames();
    m_lastYoung = 0;
    if (burstFrames > 0 && emitOldCoupleRate() > 0.f) {
      // keep all particles; the clusters below tell young and old apart
      for (const TrackedParticle& t : tracked) {
        if (t.age < uint32_t(burstFrames)) m_lastYoung++;
      }
    } else if (burstFrames > 0) {
      std::vector<FlowParticle> young;
      for (size_t i = 0, j = 0; i < particles.size(); i++) {
        const FlowParticle& pt = particles[i];
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
        if (tracked[j].age < uint32_t(burstFrames)) young.push_back(pt);
        j++;
      }
      m_lastYoung = young.size();
      particles.swap(young);
      std::vector<TrackedParticle> youngTracked;
      for (const TrackedParticle& t : tracked) {
        if (t.age < uint32_t(burstFrames)) youngTracked.push_back(t);
      }
      tracked.swap(youngTracked);
    }

    s->spheres.clear();
    const float couple = std::max(emitCoupleRate(), 0.f);
    if (gameEmitters()) {
      // Combine particles per block (smoke and fire apart): opacity-weighted centre, radius that covers the group.
      // With thousands of particles (High Particle Count) the heaviest groups are kept, so every part of a cloud is represented.
      struct Cluster { uint32_t old = 0; double wx = 0, wy = 0, wz = 0, w = 0, vx = 0, vy = 0, vz = 0, vw = 0; float minX = 1e30f, minY = 1e30f, minZ = 1e30f, maxX = -1e30f, maxY = -1e30f, maxZ = -1e30f; float size = 0.f, alpha = 0.f; uint32_t fire = 0; };
      const float block = clusterSize();
      std::unordered_map<uint64_t, Cluster> clusters;
      std::vector<Cluster> single;
      size_t trackedIndex = 0;
      for (const FlowParticle& pt : particles) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
          continue;
        }
        const TrackedParticle& tp = tracked[trackedIndex++];
        const bool isOld = burstFrames > 0 && tp.age >= uint32_t(burstFrames);
        if (pt.alpha < 0.01f || pt.size <= 0.f) {
          continue;
        }
        Cluster one;
        Cluster* cl = &one;
        if (block > 0.f) {
          const int64_t ix = int64_t(std::floor(pt.x / block)) & 0xFFFFF;
          const int64_t iy = int64_t(std::floor(pt.y / block)) & 0xFFFFF;
          const int64_t iz = int64_t(std::floor(pt.z / block)) & 0xFFFFF;
          cl = &clusters[(uint64_t(ix) << 42) | (uint64_t(iy) << 22) | (uint64_t(iz) << 2) | (isOld ? 2u : 0u) | pt.fire];
        }
        cl->old = isOld ? 1u : 0u;
        cl->wx += double(pt.x) * pt.alpha;
        cl->wy += double(pt.y) * pt.alpha;
        cl->wz += double(pt.z) * pt.alpha;
        cl->w += pt.alpha;
        if (tp.age > 0) {    // a brand-new particle has no speed yet; leave it out of the average
          cl->vx += double(tp.vx) * pt.alpha;
          cl->vy += double(tp.vy) * pt.alpha;
          cl->vz += double(tp.vz) * pt.alpha;
          cl->vw += pt.alpha;
        }
        cl->minX = std::min(cl->minX, pt.x); cl->maxX = std::max(cl->maxX, pt.x);
        cl->minY = std::min(cl->minY, pt.y); cl->maxY = std::max(cl->maxY, pt.y);
        cl->minZ = std::min(cl->minZ, pt.z); cl->maxZ = std::max(cl->maxZ, pt.z);
        cl->size = std::max(cl->size, pt.size);
        cl->alpha = std::max(cl->alpha, pt.alpha);
        cl->fire = pt.fire;
        if (block <= 0.f) {
          single.push_back(one);
        }
      }
      std::vector<Cluster> list = std::move(single);
      list.reserve(list.size() + clusters.size());
      for (auto& kv : clusters) {
        list.push_back(kv.second);
      }
      // heaviest first; ties broken by position so the order (and the smoke) is the same on every run
      std::sort(list.begin(), list.end(), [](const Cluster& a, const Cluster& b) {
        if (a.old != b.old) return a.old < b.old;    // young groups (the bursts) first, then the clouds they keep
        if (a.w != b.w) return a.w > b.w;
        if (a.wx != b.wx) return a.wx < b.wx;
        if (a.wy != b.wy) return a.wy < b.wy;
        return a.wz < b.wz;
      });
      const size_t maxCount = size_t(std::max(maxEmitters(), 0));
      if (list.size() > maxCount) {
        list.resize(maxCount);
      }
      m_lastClusterCount = clusters.size() + (block > 0.f ? 0 : list.size());
      for (const Cluster& cl : list) {
        const float cx = float(cl.wx / cl.w), cy = float(cl.wy / cl.w), cz = float(cl.wz / cl.w);
        const float spread = 0.5f * std::max(std::max(cl.maxX - cl.minX, cl.maxY - cl.minY), cl.maxZ - cl.minZ);
        const float strength = std::min(float(cl.w), 1.f) * 0.5f + cl.alpha * 0.5f;
        NvFlowEmitterSphereParams e = NvFlowEmitterSphereParams_default;
        e.luid = s->spheres.size() + 2;
        e.position = NvFlowFloat3{ cx, cy, cz };
        e.radius = std::max(cl.size * emitterRadiusScale() + spread * std::max(emitterSpreadScale(), 0.f), cellSize());
        const float vs = emitVelocityScale();
        const double vw = std::max(cl.vw, 1e-6);
        e.velocity = NvFlowFloat3{ float(cl.vx / vw) * vs, float(cl.vy / vw) * vs, float(cl.vz / vw) * vs };
        e.coupleRateVelocity = vs > 0.f ? couple : 0.f;
        e.fuel = 0.f;
        e.coupleRateFuel = 0.f;
        if (cl.old) {
          // older particle: gently keeps the smoke where the game's cloud is, no push, no speed
          e.velocity = NvFlowFloat3{ 0.f, 0.f, 0.f };
          e.coupleRateVelocity = 0.f;
          e.temperature = 0.f;
          e.coupleRateTemperature = 0.f;
          e.smoke = (cl.fire ? emitFireSmoke() : emitSmoke()) * strength;
          e.divergence = 0.f;
          e.coupleRateDivergence = 0.f;
          e.coupleRateSmoke = std::max(emitOldCoupleRate(), 0.f);
          s->spheres.push_back(e);
          continue;
        }
        if (cl.fire) {
          e.temperature = emitTemperature() * strength;
          e.coupleRateTemperature = couple;
          e.smoke = emitFireSmoke() * strength;
          e.divergence = emitDivergence() * strength;
          e.coupleRateDivergence = couple;
        } else {
          const float smokeCouple = std::max(emitSmokeCoupleRate(), 0.f);
          e.temperature = emitSmokeTemperature() * strength;
          e.coupleRateTemperature = smokeCouple;
          e.smoke = emitSmoke() * strength;
          e.divergence = emitSmokeDivergence() * strength;
          e.coupleRateDivergence = smokeCouple;
        }
        e.coupleRateSmoke = cl.fire ? couple : std::max(emitSmokeCoupleRate(), 0.f);
        s->spheres.push_back(e);
      }
    }
    if (m_hasEmitter && burst) {
      NvFlowEmitterSphereParams e = NvFlowEmitterSphereParams_default;
      e.luid = 1;
      e.position = NvFlowFloat3{ m_emitterPos[0], m_emitterPos[1], m_emitterPos[2] };
      e.radius = testEmitterRadius();
      e.velocity = NvFlowFloat3{ 0.f, 0.f, 0.f };
      e.divergence = 12.f;
      e.temperature = 3.f;
      e.fuel = 2.f;
      e.smoke = 2.f;
      e.coupleRateDivergence = 2.f;
      e.coupleRateSmoke = 2.f;
      s->spheres.push_back(e);
    }
    s->spherePtrs.resize(s->spheres.size());
    for (size_t i = 0; i < s->spheres.size(); i++) {
      s->spherePtrs[i] = &s->spheres[i];
    }

    s->version++;
    s->types[0] = { s->version, &NvFlowGridSimulateLayerParams_NvFlowReflectDataType, (NvFlowUint8**) &s->pSimulate, 1u };
    s->types[1] = { s->version, &NvFlowGridEmitterSphereParams_NvFlowReflectDataType, (NvFlowUint8**) s->spherePtrs.data(), NvFlowUint64(s->spherePtrs.size()) };
    const double simTime = double(m_step) / 60.0;    // fixed steps: the same smoke on every run
    NvFlowGridParamsDescSnapshot descSnapshot = { { s->version, s->types, 2u }, simTime, 1.f / 60.f, NV_FLOW_FALSE, nullptr, 0u };
    s->loader.gridParamsInterface.commitParams(s->gridParams, &descSnapshot);

    // one step
    NvFlowContext* context = s->loader.deviceInterface.getContext(s->deviceQueue);
    NvFlowGridRenderData renderData = {};
    NvFlowGridParamsDesc paramsDesc = {};
    NvFlowGridParamsSnapshot* snapshot = s->loader.gridParamsInterface.getParamsSnapshot(s->gridParams, simTime, 0llu);
    if (s->loader.gridParamsInterface.mapParamsDesc(s->gridParams, snapshot, &paramsDesc)) {
      s->loader.gridInterface.simulate(context, s->grid, &paramsDesc, NV_FLOW_FALSE);
      s->loader.gridInterface.getRenderData(context, s->grid, &renderData);
      s->loader.gridParamsInterface.unmapParamsDesc(s->gridParams, snapshot);
    }
    NvFlowUint64 flushedFrame = 0;
    if (s->loader.deviceInterface.flush(s->deviceQueue, &flushedFrame, nullptr, nullptr)) {
      Logger::err("[RTX-Flow] Flow device reset, Flow switched off");
      m_failed = true;
      return;
    }
    s->loader.deviceInterface.waitForFrame(s->deviceQueue, flushedFrame);
    const NvFlowUint64 lastCompleted = s->contextInterface.getLastFrameCompleted(context);
    m_step++;

    // newest finished readback of the smoke density
    const NvFlowUint8* smoke = nullptr;
    uint64_t smokeBytes = 0;
    const NvFlowUint8* temperature = nullptr;
    uint64_t temperatureBytes = 0;
    for (NvFlowUint64 i = renderData.nanoVdb.readbackCount; i > 0; i--) {
      const auto& rb = renderData.nanoVdb.readbacks[i - 1];
      if (lastCompleted >= rb.globalFrameCompleted) {
        smoke = rb.smokeNanoVdbReadback;
        smokeBytes = rb.smokeNanoVdbReadbackSize;
        temperature = rb.temperatureNanoVdbReadback;
        temperatureBytes = sim.nanoVdbExport.temperatureEnabled ? rb.temperatureNanoVdbReadbackSize : 0;
        break;
      }
    }

    // copy into a Remix buffer (host visible, renamed every frame): smoke grid, then the temperature grid at a 256-byte aligned offset
    const uint64_t temperatureOffset = (smokeBytes + 255) & ~uint64_t(255);
    if (!temperature) {
      temperatureBytes = 0;
    }
    const uint64_t totalBytes = temperatureBytes > 0 ? temperatureOffset + temperatureBytes : smokeBytes;
    if (smoke && smokeBytes > 0) {
      if (m_smokeBuffer == nullptr || m_smokeBuffer->info().size < totalBytes) {
        DxvkBufferCreateInfo info;
        info.size = std::max<VkDeviceSize>(VkDeviceSize(1) << 20, VkDeviceSize(totalBytes) * 2);
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        info.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        info.access = VK_ACCESS_SHADER_READ_BIT;
        m_smokeBuffer = ctx->getDevice()->createBuffer(info, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                                       DxvkMemoryStats::Category::RTXBuffer, "Flow smoke NanoVDB");
      }
      const DxvkBufferSliceHandle slice = m_smokeBuffer->allocSlice();
      std::memcpy(slice.mapPtr, smoke, size_t(smokeBytes));
      if (temperatureBytes > 0) {
        std::memcpy(static_cast<uint8_t*>(slice.mapPtr) + temperatureOffset, temperature, size_t(temperatureBytes));
      }
      ctx->invalidateBuffer(m_smokeBuffer, slice);
    } else {
      temperatureBytes = 0;
    }
    m_temperatureOffset = temperatureBytes > 0 ? temperatureOffset : 0;
    m_temperatureBytes = temperatureBytes;
    m_smokeBytes = smokeBytes;

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    if (logInterval() > 0 && (m_step % uint64_t(logInterval()) == 0 || m_step == 1)) {
      const Vector3 cam = ctx->getSceneManager().getCamera().getPosition(false);
      Logger::info(str::format("[RTX-Flow] cam=", int(cam.x), ",", int(cam.y), ",", int(cam.z), " particlesMin=", int(m_particleMin[0]), ",", int(m_particleMin[1]), ",", int(m_particleMin[2]),
                               " particlesMax=", int(m_particleMax[0]), ",", int(m_particleMax[1]), ",", int(m_particleMax[2]), " frame=", frame));
      Logger::info(str::format("[RTX-Flow] frame=", frame, " reflex=", reflexFrameId, " step=", m_step, " burst=", burst ? 1 : 0,
                               " particles=", m_lastParticleCount, " young=", m_lastYoung, " clusters=", m_lastClusterCount, " emitters=", s->spheres.size(), " missed=", m_missedFrames,
                               " smokeBytes=", smokeBytes, " tempBytes=", temperatureBytes, " readbacks=", renderData.nanoVdb.readbackCount, " ms=", ms));
    }
  }
}
