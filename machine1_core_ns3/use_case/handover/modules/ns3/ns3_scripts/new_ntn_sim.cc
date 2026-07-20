#include "ns3/core-module.h"
#include "ns3/geocentric-constant-position-mobility-model.h"
#include "ns3/mobility-module.h"
#include "ns3/multi-model-spectrum-channel.h"
#include "ns3/nr-module.h"

#include "json.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace ns3;
using json = nlohmann::json;

NS_LOG_COMPONENT_DEFINE("ntn_sim_dataset_only_rvt");

// -----------------------------------------------------------------------------
// Global configuration/state
// -----------------------------------------------------------------------------
static uint32_t instanceId = 0;
static int g_fifoFd = -1;
static std::string g_fifoBuffer;

static uint32_t g_logFlushEvery = 1000;
static uint64_t g_pathlossLogCounter = 0;
static bool g_verbosePairLogs = false;
static double g_lastPayloadTimestamp = 0.0;
static double g_carrierFrequencyHz = 30e9;

static std::ofstream output_gkpis;
static std::ofstream output_skpis;
static std::ofstream output_spl;
static std::ofstream outputSatPos;
static std::ofstream outputGroundPos;
static std::ofstream outputUePos;

static std::vector<Ptr<Node>> g_satNodes;
static std::vector<Ptr<Node>> g_ueNodes;
static std::vector<Ptr<GeocentricConstantPositionMobilityModel>> g_satMobs;
static std::vector<Ptr<GeocentricConstantPositionMobilityModel>> g_ueMobs;
static std::vector<std::string> g_satNames;
static std::vector<std::string> g_ueNames;
static uint32_t g_activeNumSats = 0;
static uint32_t g_activeNumUes = 0;

static std::unordered_map<std::string, std::unordered_map<std::string, double>> g_rvtByUeSat;
static std::unordered_map<std::string, std::unordered_map<std::string, double>> g_elevationByUeSat;
static std::unordered_map<std::string, std::vector<std::string>> g_candidateSatNamesByUe;
static std::unordered_map<std::string, uint32_t> g_satIndexByName;

struct LinkBudgetConstants
{
    double eirpTotalDbw = 0.0;
    double gtDbPerK = 0.0;
    double kBoltzDbwPerKHz = -228.6;
    double bwDbHz = 0.0;
};

static LinkBudgetConstants g_linkBudget;

class NodeNameTag : public Object
{
public:
    static TypeId GetTypeId()
    {
        static TypeId tid = TypeId("NodeNameTag")
                                .SetParent<Object>()
                                .AddConstructor<NodeNameTag>();
        return tid;
    }

    void SetName(const std::string& name) { m_name = name; }
    const std::string& GetName() const { return m_name; }

private:
    std::string m_name;
};

// -----------------------------------------------------------------------------
// Output files
// -----------------------------------------------------------------------------
static void
OpenOutputFiles(uint32_t id, const std::string& outputRoot)
{
    std::filesystem::path instanceDir =
        std::filesystem::path(outputRoot) / ("instance_" + std::to_string(id));

    std::filesystem::create_directories(instanceDir);

    output_gkpis.open(instanceDir / "output_Groundkpis.json", std::ios::out);
    output_skpis.open(instanceDir / "output_Satkpis.json", std::ios::out);
    output_spl.open(instanceDir / "output_Satpathloss.json", std::ios::out);
    outputSatPos.open(instanceDir / "output_sat_positions.json", std::ios::out);
    outputGroundPos.open(instanceDir / "output_ground_positions.json", std::ios::out);
    outputUePos.open(instanceDir / "output_ue_positions.json", std::ios::out);

    if (!output_gkpis.is_open() || !output_skpis.is_open() || !output_spl.is_open() ||
        !outputSatPos.is_open() || !outputGroundPos.is_open() || !outputUePos.is_open())
    {
        NS_FATAL_ERROR("Erro ao abrir arquivos de output em " << instanceDir);
    }
}

// -----------------------------------------------------------------------------
// FIFO utilities
// -----------------------------------------------------------------------------
static bool
ReadLatestLine(std::string& latestLine)
{
    latestLine.clear();

    char buf[65536];
    bool gotAnyCompleteLine = false;

    while (true)
    {
        ssize_t n = read(g_fifoFd, buf, sizeof(buf));

        if (n > 0)
        {
            g_fifoBuffer.append(buf, static_cast<size_t>(n));

            size_t pos = std::string::npos;
            while ((pos = g_fifoBuffer.find('\n')) != std::string::npos)
            {
                latestLine = g_fifoBuffer.substr(0, pos);
                g_fifoBuffer.erase(0, pos + 1);
                gotAnyCompleteLine = true;
            }
        }
        else if (n == -1 && (errno == EAGAIN || errno == EWOULDBLOCK))
        {
            break;
        }
        else if (n == 0)
        {
            break;
        }
        else
        {
            std::cerr << "Erro lendo FIFO: " << std::strerror(errno) << std::endl;
            break;
        }
    }

    return gotAnyCompleteLine;
}

// -----------------------------------------------------------------------------
// Payload extraction
// -----------------------------------------------------------------------------
static std::vector<double>
ReadVec3(const json& value, const std::string& context)
{
    if (!value.is_array() || value.size() != 3)
    {
        throw std::runtime_error("Posicao ausente ou invalida em " + context);
    }
    return value.get<std::vector<double>>();
}

static json
ExtractUePoseObject(const json& j)
{
    if (j.contains("ue_pose") && j["ue_pose"].is_object())
    {
        return j["ue_pose"];
    }

    json out = json::object();
    if (j.contains("ue_candidates") && j["ue_candidates"].is_object())
    {
        for (const auto& [ueName, ueData] : j["ue_candidates"].items())
        {
            if (ueData.is_object() && ueData.contains("pose"))
            {
                out[ueName] = ueData["pose"];
            }
        }
    }
    return out;
}

static json
ExtractSatellitePoseObject(const json& j)
{
    if (j.contains("satellite_pose") && j["satellite_pose"].is_object())
    {
        return j["satellite_pose"];
    }

    json out = json::object();
    if (j.contains("ue_candidates") && j["ue_candidates"].is_object())
    {
        for (const auto& [ueName, ueData] : j["ue_candidates"].items())
        {
            (void)ueName;
            if (!ueData.is_object() || !ueData.contains("sat_pose") || !ueData["sat_pose"].is_object())
            {
                continue;
            }
            for (const auto& [satName, satPose] : ueData["sat_pose"].items())
            {
                out[satName] = satPose;
            }
        }
    }
    return out;
}

static void
ParseRvtAndElevation(const json& j)
{
    g_rvtByUeSat.clear();
    g_elevationByUeSat.clear();

    // Preferred format: ue_candidates[ue].sat_rvt[sat] and sat_elevation[sat].
    if (j.contains("ue_candidates") && j["ue_candidates"].is_object())
    {
        for (const auto& [ueName, ueData] : j["ue_candidates"].items())
        {
            if (!ueData.is_object())
            {
                continue;
            }

            if (ueData.contains("sat_rvt") && ueData["sat_rvt"].is_object())
            {
                for (const auto& [satName, value] : ueData["sat_rvt"].items())
                {
                    if (value.is_number())
                    {
                        g_rvtByUeSat[ueName][satName] = value.get<double>();
                    }
                }
            }

            if (ueData.contains("sat_elevation") && ueData["sat_elevation"].is_object())
            {
                for (const auto& [satName, value] : ueData["sat_elevation"].items())
                {
                    if (value.is_number())
                    {
                        g_elevationByUeSat[ueName][satName] = value.get<double>();
                    }
                }
            }
        }
    }

    // Backward-compatible format: satellite_rvt[ue][sat].
    if (j.contains("satellite_rvt") && j["satellite_rvt"].is_object())
    {
        for (const auto& [ueName, satMap] : j["satellite_rvt"].items())
        {
            if (!satMap.is_object())
            {
                continue;
            }
            for (const auto& [satName, value] : satMap.items())
            {
                if (value.is_number())
                {
                    g_rvtByUeSat[ueName][satName] = value.get<double>();
                }
            }
        }
    }

    if (j.contains("satellite_elevation") && j["satellite_elevation"].is_object())
    {
        for (const auto& [ueName, satMap] : j["satellite_elevation"].items())
        {
            if (!satMap.is_object())
            {
                continue;
            }
            for (const auto& [satName, value] : satMap.items())
            {
                if (value.is_number())
                {
                    g_elevationByUeSat[ueName][satName] = value.get<double>();
                }
            }
        }
    }
}


static void
ParseCandidateSatNames(const json& j)
{
    g_candidateSatNamesByUe.clear();

    if (!j.contains("ue_candidates") || !j["ue_candidates"].is_object())
    {
        return;
    }

    for (const auto& [ueName, ueData] : j["ue_candidates"].items())
    {
        if (!ueData.is_object() || !ueData.contains("sat_pose") || !ueData["sat_pose"].is_object())
        {
            continue;
        }

        auto& candidates = g_candidateSatNamesByUe[ueName];
        candidates.clear();
        candidates.reserve(ueData["sat_pose"].size());

        for (const auto& [satName, satPose] : ueData["sat_pose"].items())
        {
            (void)satPose;
            candidates.push_back(satName);
        }
    }
}

static std::optional<double>
LookupNestedDouble(const std::unordered_map<std::string, std::unordered_map<std::string, double>>& table,
                   const std::string& ueName,
                   const std::string& satName)
{
    auto itUe = table.find(ueName);
    if (itUe == table.end())
    {
        return std::nullopt;
    }
    auto itSat = itUe->second.find(satName);
    if (itSat == itUe->second.end())
    {
        return std::nullopt;
    }
    return itSat->second;
}

// -----------------------------------------------------------------------------
// Node/mobility creation and update
// -----------------------------------------------------------------------------

static Ptr<NodeNameTag>
GetOrCreateNameTag(Ptr<Node> node)
{
    Ptr<NodeNameTag> tag = node->GetObject<NodeNameTag>();
    if (!tag)
    {
        tag = CreateObject<NodeNameTag>();
        node->AggregateObject(tag);
    }
    return tag;
}

static void
EnsureSatelliteCapacity(uint32_t requiredSize)
{
    while (g_satMobs.size() < requiredSize)
    {
        Ptr<Node> node = CreateObject<Node>();

        Ptr<GeocentricConstantPositionMobilityModel> mob =
            CreateObject<GeocentricConstantPositionMobilityModel>();

        node->AggregateObject(mob);

        Ptr<NodeNameTag> tag = CreateObject<NodeNameTag>();
        tag->SetName("");
        node->AggregateObject(tag);

        g_satNodes.push_back(node);
        g_satMobs.push_back(mob);
        g_satNames.push_back("");
    }
}

static void
EnsureUeCapacity(uint32_t requiredSize)
{
    while (g_ueMobs.size() < requiredSize)
    {
        Ptr<Node> node = CreateObject<Node>();

        Ptr<GeocentricConstantPositionMobilityModel> mob =
            CreateObject<GeocentricConstantPositionMobilityModel>();

        node->AggregateObject(mob);

        Ptr<NodeNameTag> tag = CreateObject<NodeNameTag>();
        tag->SetName("");
        node->AggregateObject(tag);

        g_ueNodes.push_back(node);
        g_ueMobs.push_back(mob);
        g_ueNames.push_back("");
    }
}

static void
CreateUeNodes(NodeContainer& ueNodes, const json& j)
{
    json positions = ExtractUePoseObject(j);
    if (!positions.is_object() || positions.empty())
    {
        throw std::runtime_error("Payload sem UEs validos em 'ue_pose' ou 'ue_candidates'.");
    }

    ueNodes.Create(static_cast<uint32_t>(positions.size()));
    g_ueNodes.clear();
    g_ueMobs.clear();
    g_ueNames.clear();

    uint32_t i = 0;
    for (const auto& [name, value] : positions.items())
    {
        std::vector<double> coords = ReadVec3(value, "UE " + name);

        Ptr<Node> node = ueNodes.Get(i);
        Ptr<GeocentricConstantPositionMobilityModel> mob =
            CreateObject<GeocentricConstantPositionMobilityModel>();
        mob->SetGeocentricPosition(Vector(coords[0], coords[1], coords[2]));
        node->AggregateObject(mob);

        Ptr<NodeNameTag> tag = CreateObject<NodeNameTag>();
        tag->SetName(name);
        node->AggregateObject(tag);

        g_ueNodes.push_back(node);
        g_ueMobs.push_back(mob);
        g_ueNames.push_back(name);
        ++i;
    }

    g_activeNumUes = static_cast<uint32_t>(g_ueMobs.size());
}

static void
CreateSatelliteNodes(NodeContainer& satNodes, const json& j)
{
    json positions = ExtractSatellitePoseObject(j);
    if (!positions.is_object() || positions.empty())
    {
        throw std::runtime_error("Payload sem satelites validos em 'satellite_pose' ou 'ue_candidates[*].sat_pose'.");
    }

    satNodes.Create(static_cast<uint32_t>(positions.size()));
    g_satNodes.clear();
    g_satMobs.clear();
    g_satNames.clear();
    g_satIndexByName.clear();

    uint32_t i = 0;
    for (const auto& [name, value] : positions.items())
    {
        std::vector<double> coords = ReadVec3(value, "satelite " + name);

        Ptr<Node> node = satNodes.Get(i);
        Ptr<GeocentricConstantPositionMobilityModel> mob =
            CreateObject<GeocentricConstantPositionMobilityModel>();
        mob->SetGeocentricPosition(Vector(coords[0], coords[1], coords[2]));
        node->AggregateObject(mob);

        Ptr<NodeNameTag> tag = CreateObject<NodeNameTag>();
        tag->SetName(name);
        node->AggregateObject(tag);

        g_satNodes.push_back(node);
        g_satMobs.push_back(mob);
        g_satNames.push_back(name);
        g_satIndexByName[name] = i;
        ++i;
    }

    g_activeNumSats = static_cast<uint32_t>(g_satMobs.size());
}

static void
UpdateMobilityFromPayload(const json& j)
{
    if (j.contains("timestamp") && j["timestamp"].is_number())
    {
        g_lastPayloadTimestamp = j["timestamp"].get<double>();
    }

    ParseRvtAndElevation(j);
    ParseCandidateSatNames(j);

    json satPositions = ExtractSatellitePoseObject(j);
    EnsureSatelliteCapacity(static_cast<uint32_t>(satPositions.size()));
    g_satIndexByName.clear();

    uint32_t satIndex = 0;
    for (const auto& [name, value] : satPositions.items())
    {
        std::vector<double> coords = ReadVec3(value, "satelite " + name);
        g_satMobs[satIndex]->SetGeocentricPosition(Vector(coords[0], coords[1], coords[2]));
        g_satNames[satIndex] = name;
        if (satIndex < g_satNodes.size())
        {
            GetOrCreateNameTag(g_satNodes[satIndex])->SetName(name);
        }
        g_satIndexByName[name] = satIndex;

        ++satIndex;
    }
    g_activeNumSats = satIndex;

    json uePositions = ExtractUePoseObject(j);
    EnsureUeCapacity(static_cast<uint32_t>(uePositions.size()));

    uint32_t ueIndex = 0;
    for (const auto& [name, value] : uePositions.items())
    {
        std::vector<double> coords = ReadVec3(value, "UE " + name);
        g_ueMobs[ueIndex]->SetGeocentricPosition(Vector(coords[0], coords[1], coords[2]));
        g_ueNames[ueIndex] = name;
        if (ueIndex < g_ueNodes.size())
        {
            GetOrCreateNameTag(g_ueNodes[ueIndex])->SetName(name);
        }

        ++ueIndex;
    }
    g_activeNumUes = ueIndex;
}

// -----------------------------------------------------------------------------
// Channel and logging
// -----------------------------------------------------------------------------
static Ptr<PropagationLossModel>
CreatePropagationLossModel(const std::string& scenario, double carrierFrequencyHz)
{
    Ptr<NrChannelHelper> channelHelper = CreateObject<NrChannelHelper>();
    channelHelper->ConfigureFactories(scenario, "Default");
    channelHelper->SetChannelConditionModelAttribute("UpdatePeriod", TimeValue(Seconds(1)));
    channelHelper->SetPathlossAttribute("Frequency", DoubleValue(carrierFrequencyHz));
    channelHelper->SetPathlossAttribute("ShadowingEnabled", BooleanValue(true));
    Ptr<SpectrumChannel> channel = channelHelper->CreateChannel();
    Ptr<MultiModelSpectrumChannel> mmChannel = DynamicCast<MultiModelSpectrumChannel>(channel);

    if (!mmChannel)
    {
        NS_FATAL_ERROR("Nao foi possivel converter SpectrumChannel para MultiModelSpectrumChannel.");
    }

    Ptr<PropagationLossModel> plModel = mmChannel->GetPropagationLossModel();
    if (!plModel)
    {
        NS_FATAL_ERROR("PropagationLossModel nulo.");
    }

    return plModel;
}

static void
LogNodePositions()
{
    const double now = Simulator::Now().GetSeconds();

    json jSat;
    jSat["time"] = now;
    jSat["timestamp"] = g_lastPayloadTimestamp;
    jSat["nodes"] = json::array();

    for (uint32_t i = 0; i < g_activeNumSats && i < g_satMobs.size(); ++i)
    {
        Vector pos = g_satMobs[i]->GetGeocentricPosition();
        jSat["nodes"].push_back({{"name", g_satNames[i]}, {"x", pos.x}, {"y", pos.y}, {"z", pos.z}});
    }
    outputSatPos << jSat.dump() << '\n';

    json jUe;
    jUe["time"] = now;
    jUe["timestamp"] = g_lastPayloadTimestamp;
    jUe["nodes"] = json::array();

    for (uint32_t i = 0; i < g_activeNumUes && i < g_ueMobs.size(); ++i)
    {
        Vector pos = g_ueMobs[i]->GetGeocentricPosition();
        jUe["nodes"].push_back({{"id", i}, {"name", g_ueNames[i]}, {"ecef", { {"x", pos.x}, {"y", pos.y}, {"z", pos.z} }}});
    }
    outputUePos << jUe.dump() << '\n';
}

static void
PrintAllPairPathloss(Ptr<PropagationLossModel> plModel)
{
    const double now = Simulator::Now().GetSeconds();
    
    for (uint32_t u = 0; u < g_activeNumUes && u < g_ueMobs.size(); ++u)
    {
        Ptr<MobilityModel> ueMob = DynamicCast<MobilityModel>(g_ueMobs[u]);
        if (!ueMob)
        {
            continue;
        }

        const std::string& ueName = g_ueNames[u];

        std::vector<std::string> candidateSatNames;
        auto itCandidates = g_candidateSatNamesByUe.find(ueName);
        if (itCandidates != g_candidateSatNamesByUe.end() && !itCandidates->second.empty())
        {
            candidateSatNames = itCandidates->second;
        }
        else
        {
            // Backward-compatible fallback: if the payload does not contain
            // ue_candidates[ue].sat_pose, measure UE x all active satellites.
            candidateSatNames.reserve(g_activeNumSats);
            for (uint32_t g = 0; g < g_activeNumSats && g < g_satNames.size(); ++g)
            {
                candidateSatNames.push_back(g_satNames[g]);
            }
        }

        uint32_t candidateLocalId = 0;
        for (const std::string& satName : candidateSatNames)
        {
            auto itSatIndex = g_satIndexByName.find(satName);
            if (itSatIndex == g_satIndexByName.end())
            {
                if (g_verbosePairLogs)
                {
                    std::cout << "Skipping UE=" << ueName
                              << " candidate satellite not present in current satellite_pose: "
                              << satName << std::endl;
                }
                ++candidateLocalId;
                continue;
            }

            const uint32_t g = itSatIndex->second;
            if (g >= g_satMobs.size())
            {
                ++candidateLocalId;
                continue;
            }

            Ptr<MobilityModel> satMob = DynamicCast<MobilityModel>(g_satMobs[g]);
            if (!satMob)
            {
                ++candidateLocalId;
                continue;
            }


            // With txPower = 0 dBm, CalcRxPower returns -pathloss in dBm.
            const double rxPowerDbm = plModel->CalcRxPower(0.0, satMob, ueMob);
            const double pathlossDb = -rxPowerDbm;

            const double snrDb = g_linkBudget.eirpTotalDbw +
                                 g_linkBudget.gtDbPerK -
                                 g_linkBudget.kBoltzDbwPerKHz -
                                 pathlossDb -
                                 g_linkBudget.bwDbHz;

            const double snrLinear = std::pow(10.0, snrDb / 10.0);
            const double es = std::log2(1.0 + snrLinear);
            
            const double distanceM = satMob->GetDistanceFrom(ueMob);
            const double distanceKm = distanceM / 1000.0;
            const double frequencyMHz = g_carrierFrequencyHz / 1e6;

            double fsplDb = std::numeric_limits<double>::quiet_NaN();

            if (distanceKm > 0.0 && frequencyMHz > 0.0)
            {
                fsplDb =
                    32.45 +
                    20.0 * std::log10(distanceKm) +
                    20.0 * std::log10(frequencyMHz);
            }

            const double excessLossDb = pathlossDb - fsplDb;
            
            if (g_verbosePairLogs)
            {
                std::cout << "t=" << now
                          << " payload_ts=" << g_lastPayloadTimestamp
                          << " UE=" << ueName
                          << " candidate_id=" << candidateLocalId
                          << " gNB=" << satName
                          << " pathloss=" << pathlossDb
                          << " snrDb=" << snrDb
                          << " es=" << es << std::endl;
            }

            json row;
            row["time"] = now;
            row["timestamp"] = g_lastPayloadTimestamp;
            row["event"] = "ue_measurement";
            row["instance_id"] = instanceId;
            row["ue_local_id"] = u;
            row["ue_name"] = ueName;
            row["candidate_local_id"] = candidateLocalId;
            row["gnb_local_id"] = g;
            row["gnb_name"] = satName;
            row["pathloss"] = pathlossDb;
            row["snrdB"] = snrDb;
            row["esbps"] = es;
            row["distance_m"] = distanceM;
            row["fspl_db"] = fsplDb;
            row["excess_loss_db"] = excessLossDb;

            const auto rvt = LookupNestedDouble(g_rvtByUeSat, ueName, satName);
            const auto elevation = LookupNestedDouble(g_elevationByUeSat, ueName, satName);

            if (rvt.has_value())
            {
                row["rvt_s"] = rvt.value();
            }
            else
            {
                row["rvt_s"] = nullptr;
            }

            if (elevation.has_value())
            {
                row["elevation_deg"] = elevation.value();
            }
            else
            {
                row["elevation_deg"] = nullptr;
            }

            output_spl << row.dump() << '\n';

            if (++g_pathlossLogCounter % g_logFlushEvery == 0)
            {
                output_spl.flush();
            }

            ++candidateLocalId;
        }
    }
}

static void
ApplyMobilityAndMeasure(Ptr<PropagationLossModel> plModel, Time pollPeriod)
{
    std::string latestLine;
    if (ReadLatestLine(latestLine))
    {
        try
        {
            json j = json::parse(latestLine);
            UpdateMobilityFromPayload(j);
            PrintAllPairPathloss(plModel);
            LogNodePositions();
        }
        catch (const std::exception& ex)
        {
            std::cerr << "Erro ao processar payload de mobilidade: " << ex.what() << std::endl;
        }
    }

    Simulator::Schedule(pollPeriod, &ApplyMobilityAndMeasure, plModel, pollPeriod);
}

// -----------------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------------
int
main(int argc, char* argv[])
{
    std::string outputRoot = "/home/caio/Documents/gitProjects/myProjects/Distributed_Caviar/Dataset/raw/resultsns3_20";
    std::string mobilityFifo = "mobility.fifo";
    std::string scenarioNTN = "NTN-Rural";

    double carrierFrequencyHz = 30e9;
    g_carrierFrequencyHz = carrierFrequencyHz;
    double satBandwidthHz = 250e6;
    double satTxDensityDbwMHz = -4.0;
    double gtDbPerK = 15.9;
    double simTimeS = 10.0;
    double fifoPollMs = 1000.0;

    CommandLine cmd(__FILE__);
    cmd.AddValue("instanceId", "ID da instancia ns-3", instanceId);
    cmd.AddValue("mobilityFifo", "FIFO de mobilidade", mobilityFifo);
    cmd.AddValue("outputRoot", "Diretorio raiz dos logs", outputRoot);
    cmd.AddValue("scenarioNTN", "Cenario do NrChannelHelper", scenarioNTN);
    cmd.AddValue("satBandwidthHz", "Largura de banda usada no calculo de SNR", satBandwidthHz);
    cmd.AddValue("satTxDensityDbwMHz", "EIRP spectral density em dBW/MHz", satTxDensityDbwMHz);
    cmd.AddValue("gtDbPerK", "G/T do receptor em dB/K", gtDbPerK);
    cmd.AddValue("simTimeS", "Tempo de simulacao em segundos", simTimeS);
    cmd.AddValue("fifoPollMs", "Periodo de polling do FIFO em ms", fifoPollMs);
    cmd.AddValue("verbosePairLogs", "Imprime cada par UE-gNB no terminal", g_verbosePairLogs);
    cmd.AddValue("logFlushEvery", "Flush do log de pathloss a cada N linhas", g_logFlushEvery);
    cmd.AddValue("carrierFrequencyHz",
             "Frequencia central da portadora em Hz usada no modelo de path loss",
             carrierFrequencyHz);
    cmd.Parse(argc, argv);

    OpenOutputFiles(instanceId, outputRoot);

    std::cout << "Starting dataset-only NTN simulation instance " << instanceId << std::endl;

    g_linkBudget.eirpTotalDbw = satTxDensityDbwMHz + 10.0 * std::log10(satBandwidthHz / 1e6);
    g_linkBudget.gtDbPerK = gtDbPerK;
    g_linkBudget.kBoltzDbwPerKHz = -228.6;
    g_linkBudget.bwDbHz = 10.0 * std::log10(satBandwidthHz);

    g_fifoFd = open(mobilityFifo.c_str(), O_RDONLY | O_NONBLOCK);
    if (g_fifoFd < 0)
    {
        std::cerr << "Erro abrindo FIFO " << mobilityFifo << ": " << std::strerror(errno) << std::endl;
        return 1;
    }

    std::string latestLine;
    while (!ReadLatestLine(latestLine))
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    json initialPayload = json::parse(latestLine);
    if (initialPayload.contains("timestamp") && initialPayload["timestamp"].is_number())
    {
        g_lastPayloadTimestamp = initialPayload["timestamp"].get<double>();
    }
    ParseRvtAndElevation(initialPayload);
    ParseCandidateSatNames(initialPayload);

    NodeContainer ueSatNodeContainer;
    NodeContainer gnbSatNodeContainer;
    CreateUeNodes(ueSatNodeContainer, initialPayload);
    CreateSatelliteNodes(gnbSatNodeContainer, initialPayload);

    std::cout << "Initial UEs: " << g_activeNumUes
              << ", initial unique candidate satellites: " << g_activeNumSats
              << ", measurement mode: each UE x its own candidate list" << std::endl;

    Ptr<PropagationLossModel> plModel = CreatePropagationLossModel(scenarioNTN, carrierFrequencyHz);

    // Measure the first payload immediately. Later measurements only happen after new FIFO data.
    PrintAllPairPathloss(plModel);
    LogNodePositions();

    Simulator::Schedule(MilliSeconds(static_cast<uint64_t>(fifoPollMs)),
                        &ApplyMobilityAndMeasure,
                        plModel,
                        MilliSeconds(static_cast<uint64_t>(fifoPollMs)));

    //Simulator::Stop(Seconds(simTimeS));
    Simulator::Run();
    Simulator::Destroy();

    output_spl.flush();
    outputSatPos.flush();
    outputUePos.flush();

    if (g_fifoFd >= 0)
    {
        close(g_fifoFd);
        g_fifoFd = -1;
    }

    return 0;
}