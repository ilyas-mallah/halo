"""Gemma 4 expert placement: the fit, the id to slot map, the memory plan, the layer's output and gradients
under a permutation, the seam where routed ids become slots, what a checkpoint addresses, the census arithmetic of the
fit, and the row exchange itself on gloo ranks at the Gemma bank shape."""

from __future__ import annotations

import copy
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.multiprocessing.spawn import spawn

from halo.checkpoint.format import EP_SHARD_KEY_INFIX
from halo.checkpoint.parallel.ep import _rank_shard
from halo.distributed.expert_parallel.deepep.capacity import ep_dispatch_capacity
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.placement import (
    CAPACITY_PERCENT,
    ENV_WARMUP,
    ExpertPlacement,
    MemoryReading,
    block_totals,
    match_blocks_to_ranks,
    place_greedily,
    place_keeping_rows,
    placement_memory_plan,
    placement_warmup_steps,
)
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.trainers.parallelism.expert_placement import ExpertPlacementMixin
from tests.common.parallelism import single_process_ep_config
from tests.cpu.parallelism.test_ep_vs_reference_equivalence_cpu import E, _experts_inputs, _gemma4_experts

GIB = 1024**3
# Reversed ids: every slot lands on the far end of the expert axis, which no contiguous run reaches.
ROW = tuple(reversed(range(E)))
_DTYPE_IDS = {torch.float64: "fp64", torch.float32: "fp32"}
# Only the order of a token's weighted sum moves under a placement; the sibling harness's band is 2e-6 in fp32.
_BAND = {torch.float64: 1e-12, torch.float32: 2e-6}

# The routed-expert census of the Gemma 4 free-checks run (24 forwards x 30 layers x 128 experts at 8192 tokens,
# top 8), one row a layer, scaled to a single 8192-token forward: the layer's mean over the 24 forwards, the
# remainders dealt to the largest fractional parts, so every row sums to 65,536 routes. The fit, the imbalance and
# the capacity margins below are the census arithmetic the placement decision reads.
CENSUS_LAYERS = tuple(
    tuple(int(value) for value in row.split(","))
    for row in (
        "869,1388,143,455,21,443,197,1489,31,148,284,30,29,114,73,81,317,70,102,7,194,457,769,49,321,487,1906,162,77,26,28,1203,1462,3084,169,28,26,212,367,3466,0,697,0,4,12,8,1512,3984,852,41,2099,662,376,3539,962,1054,67,1,13,194,459,17,6,28,511,28,31,69,2691,248,924,54,158,266,757,286,923,1521,347,45,75,43,0,95,334,25,81,25,40,163,1750,586,318,38,102,12,32,35,18,1801,71,22,958,461,589,374,108,530,170,56,73,152,441,936,287,286,208,131,137,26,10,718,266,50,3317,324,2393,639",
        "1043,157,109,43,125,471,1358,390,2060,655,243,823,625,473,16,289,727,0,257,0,2364,690,859,107,123,1020,608,1467,55,682,790,838,60,117,429,466,116,468,385,345,174,1812,838,0,82,169,2225,784,44,578,426,860,61,819,88,247,385,32,0,542,393,87,105,9,966,461,193,627,58,278,49,291,758,702,750,0,111,228,164,1389,980,1298,1115,602,131,1272,174,572,43,954,452,18,70,450,411,22,1175,751,888,664,846,144,402,987,920,521,221,39,45,253,130,74,371,119,160,645,453,304,1760,1578,878,96,515,1155,158,654,0,428",
        "2160,852,457,1426,110,1128,273,1047,89,1063,1407,98,5,762,163,1606,156,406,119,1004,755,51,2,126,754,162,554,240,490,1070,0,60,101,145,653,649,44,841,1044,242,517,428,236,1080,137,32,286,472,182,540,2965,82,248,35,78,617,164,35,1462,1461,1081,161,565,167,1015,499,631,660,292,1207,64,720,1435,108,94,93,1029,596,76,34,484,186,98,133,569,926,476,608,591,0,120,95,576,1569,4,784,225,622,423,210,1008,0,1081,350,322,34,385,635,1203,823,661,133,854,24,63,1063,351,425,85,104,399,112,472,194,907,226,57,968",
        "165,1512,365,153,1598,82,682,0,189,524,681,504,378,254,163,812,1778,1192,191,730,855,444,150,445,285,1002,244,67,3446,1847,194,235,165,190,160,137,259,23,255,603,41,1,73,276,1145,853,612,1424,4,1596,78,861,529,623,209,175,74,312,187,275,890,177,767,9,171,563,796,1044,89,274,181,149,94,206,154,1228,100,1726,51,1025,1307,925,17,156,1485,1462,226,70,387,585,542,3029,1886,101,871,45,105,94,133,914,302,20,1092,884,306,890,250,311,336,192,48,75,920,291,552,2,263,17,246,162,598,119,52,467,0,461,31,308",
        "253,3612,705,241,79,59,2,493,3286,545,376,0,274,485,371,221,1,162,427,215,45,17,220,4534,332,5,102,3723,252,288,256,59,765,1065,526,533,256,230,341,179,696,354,266,149,81,83,260,1143,8,406,40,73,326,39,372,4640,3,506,14,260,32,149,302,677,98,1,119,18,763,197,187,290,790,348,4659,705,470,1668,159,230,486,1,218,39,91,349,36,369,135,573,430,32,368,620,178,473,31,70,196,5,868,2,298,184,47,186,19,533,133,218,402,453,389,338,20,7,255,275,25,4618,511,105,937,43,751,1377,143,583",
        "1328,49,39,25,156,68,182,2960,6,1610,303,133,0,2400,1115,1251,569,342,955,102,129,185,77,79,243,2352,829,61,894,329,172,109,617,137,1678,31,266,1452,850,206,165,422,1705,1518,99,5416,219,507,247,1389,71,626,85,688,359,570,835,15,76,351,353,102,5,33,134,64,2179,56,241,454,361,646,34,193,51,328,261,153,800,312,1097,23,484,482,424,214,380,480,174,145,0,746,1196,723,51,284,45,903,426,12,716,111,163,1,53,1633,482,147,23,357,357,270,436,93,1002,39,442,374,1296,249,268,55,54,33,947,188,784,262",
        "1030,8,176,109,990,1213,84,1599,929,747,901,249,80,548,6,1179,0,233,675,525,26,1788,431,247,275,524,155,360,378,520,275,500,149,799,192,129,1758,3077,449,2501,505,102,120,151,324,1285,272,253,126,490,294,42,133,150,18,141,132,1095,35,210,242,1786,185,263,83,1287,6,936,91,1350,172,62,1236,134,108,191,63,22,200,178,1053,489,29,747,923,827,2008,101,1546,45,131,150,916,254,502,161,409,36,1430,1238,1162,491,130,791,104,221,594,424,146,430,490,202,24,132,192,43,354,85,103,2364,428,1026,1102,611,301,47,56,201",
        "221,1793,772,33,187,1605,58,12,81,229,60,121,38,354,1057,2,873,727,792,563,67,608,221,990,99,379,787,1104,208,1342,6,547,398,1113,308,76,1273,3833,885,281,1521,743,657,235,222,628,528,186,149,1817,7,167,155,54,201,1025,263,1445,1207,82,13,532,82,76,549,172,75,286,290,73,920,96,159,847,2000,664,2388,125,17,496,1221,1283,262,96,128,256,723,338,149,1984,54,815,525,3,27,85,64,281,362,578,11,555,1120,104,174,432,55,808,23,72,286,562,398,672,218,91,68,65,731,96,161,0,196,175,937,18,266,2753",
        "154,254,360,433,229,982,53,293,775,78,874,275,406,183,1400,73,89,289,76,261,1382,775,132,1193,96,553,376,42,454,52,322,170,116,38,647,1135,643,756,357,117,2,74,253,905,66,526,50,619,942,25,113,201,1088,1022,52,133,144,472,53,914,22,26,871,2,274,72,320,1607,276,452,96,150,463,45,558,771,685,591,1447,150,803,109,408,684,68,90,628,25,1321,283,2940,125,142,119,1058,1458,125,574,60,1184,369,127,917,30,947,287,787,186,276,807,331,170,1416,470,425,3610,1635,2812,368,720,811,184,556,62,38,199,365,1002",
        "100,96,86,26,196,693,237,38,335,260,443,1013,91,316,551,103,173,1313,177,44,469,283,126,204,79,572,327,218,169,24,701,870,11,168,859,821,466,192,143,7,826,506,134,72,605,303,483,1181,306,504,920,157,372,1271,421,419,2070,206,1258,1220,0,120,394,3566,267,194,364,695,221,393,18,990,1595,541,60,30,176,1017,1223,119,1488,77,195,165,56,1297,61,699,71,225,313,286,70,722,1210,58,696,154,226,922,1604,429,261,1896,396,581,398,1158,196,1046,973,163,536,855,174,100,661,645,419,1267,567,1613,119,950,25,415,539,342",
        "831,462,845,99,410,577,178,135,199,320,513,191,1247,104,152,734,457,121,245,224,75,108,158,239,341,611,107,1273,6,249,767,624,310,191,674,894,601,59,444,204,688,407,874,188,18,1160,85,1446,333,1354,576,152,295,178,774,1050,121,1334,113,459,461,257,942,144,901,413,2167,981,166,173,96,219,630,334,963,131,290,611,588,234,28,269,122,460,107,1979,1265,197,81,927,448,71,213,1142,227,689,351,844,244,415,62,923,709,1577,211,330,250,273,96,146,3677,122,962,134,338,208,386,317,639,222,10,107,958,1292,2284,79,810,50",
        "72,19,496,290,18,572,172,95,416,482,1998,224,94,1052,425,582,132,62,1117,249,717,161,79,278,45,288,466,206,150,876,209,105,64,107,142,1104,112,2542,146,801,246,1873,59,85,78,345,26,678,140,36,306,926,253,232,116,1173,2190,425,1050,83,2390,99,205,131,285,698,91,589,2522,331,102,138,1208,793,244,773,117,244,81,204,336,60,616,116,1201,1101,925,163,130,543,186,106,968,23,143,408,156,230,594,1607,109,287,69,781,674,117,900,1024,221,724,663,3132,1777,361,222,12,1001,23,762,24,129,720,360,908,708,540,560,386",
        "1031,257,124,51,148,203,264,1211,220,290,15,1345,1185,12,352,141,1218,319,2972,112,708,807,118,187,138,2762,215,217,94,783,515,108,273,203,72,145,34,318,329,875,212,4,134,1181,197,113,313,118,660,27,1448,660,435,1002,513,1063,182,1436,92,31,371,418,963,151,623,758,625,83,3410,1165,500,1620,150,2656,700,503,40,598,283,522,19,1137,440,1518,154,314,42,538,207,954,68,63,716,293,43,96,896,1123,15,130,356,103,464,1088,279,103,61,99,1633,108,246,78,488,727,220,299,160,148,827,102,427,907,165,65,25,266,968,27",
        "241,441,237,751,180,875,318,221,1079,197,198,393,486,28,244,61,793,316,440,6,84,485,428,301,24,2730,108,685,163,583,86,2158,225,295,111,1815,1059,124,33,106,8,336,1246,648,282,368,73,385,641,576,297,613,259,201,317,49,416,551,103,101,187,998,193,716,703,674,271,136,445,378,91,509,524,113,1037,45,69,659,55,804,89,94,479,461,34,173,95,447,156,133,2599,356,86,215,493,167,524,407,136,167,1048,745,220,550,26,28,221,1806,544,1071,73,796,273,133,3435,118,346,72,145,197,5149,150,237,945,569,106,3320,717",
        "84,620,397,625,612,561,635,586,12,283,7,722,191,372,341,2,26,150,75,131,152,1196,242,758,126,657,450,418,172,201,247,48,260,645,230,693,332,239,13,133,3782,54,500,64,191,415,411,278,25,34,439,1441,73,193,70,158,3214,139,884,362,245,754,45,88,288,140,849,371,690,399,310,112,1160,7,112,292,66,246,420,511,215,142,844,243,402,386,2421,593,745,1602,639,77,498,1789,537,767,70,242,89,96,114,796,332,146,310,563,1636,42,65,120,13,3783,151,932,133,3960,254,505,431,1910,131,1213,730,129,423,161,205,475",
        "312,231,490,26,2145,548,539,17,191,78,768,525,227,841,135,314,290,1246,361,44,3,98,51,572,181,218,765,104,89,536,174,839,495,37,318,859,55,77,1,168,130,704,198,1669,599,86,842,272,52,879,87,157,3266,6,56,103,650,84,152,171,546,623,674,971,694,767,883,214,1895,1143,9,3739,233,97,1227,1158,135,2851,83,474,536,64,387,3396,70,176,41,537,57,160,395,434,886,364,13,192,184,37,73,106,9,41,780,930,57,1029,621,64,2078,214,964,423,404,1454,279,665,4,99,36,852,31,93,845,673,741,11,69,415",
        "689,0,152,45,1642,431,77,788,110,31,50,2072,312,254,265,1,134,2658,15,50,23,188,513,308,4154,8,121,285,139,34,514,109,596,146,51,7,1999,426,352,57,946,883,499,61,504,931,246,119,82,0,60,265,526,718,246,590,1640,524,345,246,13,26,254,118,34,57,5,769,1576,52,524,1721,3437,3360,67,515,211,14,77,420,293,21,17,110,84,2,129,503,644,977,78,8,1798,1340,1174,0,55,1137,1118,1235,30,43,483,97,678,1860,949,331,195,301,11,103,77,681,1305,758,822,48,417,104,296,0,896,359,773,513,108,88",
        "4,164,104,1309,288,199,189,116,87,22,32,616,556,152,637,861,1,1413,1775,151,31,97,354,942,35,776,16,359,5120,4070,47,91,140,570,3,146,37,4,62,149,3,830,211,4794,1869,4,574,94,49,96,419,192,247,59,354,47,704,46,24,187,27,85,587,978,336,104,663,1,18,95,0,102,60,3,66,108,1269,96,27,109,448,1,76,60,546,48,710,572,1909,2766,111,415,34,1014,706,551,629,81,151,412,32,2577,1432,24,41,0,650,909,372,217,157,95,1530,26,487,186,491,302,499,1409,2990,97,376,1337,33,344,0,421",
        "600,626,737,110,230,63,686,118,294,64,692,324,84,70,494,1103,254,96,334,60,321,11,158,34,43,956,605,0,30,30,121,124,70,140,372,56,2542,2,75,3605,18,42,4272,239,14,369,250,157,568,1056,45,933,168,5822,918,13,351,1761,125,135,16,509,552,217,274,3,490,422,47,106,877,508,80,32,2644,32,115,941,76,1,0,86,181,806,57,113,490,62,609,70,270,211,190,772,65,249,74,95,154,84,256,1729,20,1644,42,1908,27,1,136,92,45,295,157,491,37,11,71,523,11,579,530,2730,7236,160,149,75,15,396",
        "10,873,139,3,0,4933,58,570,0,99,244,199,16,167,138,610,433,1,260,4479,314,855,224,27,514,571,452,1566,3366,33,866,31,4,97,483,414,377,528,69,2748,70,72,303,180,170,78,68,43,79,242,123,5222,174,2568,102,681,43,861,124,58,86,5,344,102,638,458,632,101,141,45,4791,278,3,42,151,65,5,4,499,387,510,4,207,41,334,239,973,3250,437,221,161,260,328,117,1207,447,37,142,143,602,104,206,66,180,159,1,99,583,777,565,167,35,48,232,464,777,167,2685,75,116,170,26,30,497,97,106,8,627",
        "2,2464,85,317,51,90,1,35,305,1562,146,67,1121,521,62,19,235,1996,342,89,0,375,5110,403,30,250,651,215,195,457,957,70,1778,442,1582,107,345,68,513,25,47,547,697,103,86,196,114,102,121,11,90,1160,246,9,502,670,90,146,1720,401,203,315,59,69,549,759,1991,940,262,123,58,97,54,476,125,95,616,661,122,292,357,0,791,973,2616,403,171,195,61,119,270,826,1028,40,1767,374,80,319,49,109,614,57,22,3066,182,1715,6618,847,200,8,14,7,209,468,9,74,661,224,163,840,152,247,56,175,24,44,266,19",
        "387,315,844,350,5,67,94,309,221,1028,390,742,8,91,28,375,411,59,6,103,144,80,6363,31,133,223,156,182,1,403,155,137,231,69,278,473,665,89,3253,794,3374,1281,630,505,627,22,115,653,236,565,522,177,1563,759,871,105,636,519,1006,228,105,4963,571,40,327,105,72,1733,530,379,613,615,86,342,107,427,295,60,1092,569,223,355,105,36,482,49,1357,115,16,139,8,22,2,460,3895,26,1,282,114,91,40,122,8,274,55,379,168,501,293,131,619,92,4,148,28,54,724,2469,34,38,238,932,631,102,928,436,921,271",
        "52,58,82,8,21,10,449,231,202,43,590,222,56,102,539,443,4735,51,72,1616,515,999,232,6,331,996,43,144,368,51,5,533,656,6321,937,168,38,625,840,586,442,33,1099,164,3573,65,184,239,851,597,8,70,49,810,427,406,26,557,109,1,1156,142,59,264,28,239,11,124,437,271,244,92,514,100,188,121,314,3328,588,20,206,417,638,569,495,238,25,17,8,98,112,553,313,574,1169,55,568,339,305,196,175,539,61,513,3704,72,71,4237,9,434,458,736,5,61,226,259,432,39,235,119,81,476,376,1144,1167,106,317,663",
        "169,300,51,90,1618,1371,9,892,666,161,296,604,131,4074,746,23,22,669,170,525,37,478,1399,2701,8,21,293,228,96,923,115,584,11,190,82,38,444,125,76,218,263,324,310,28,789,168,201,662,1,12,2198,58,459,565,674,45,124,678,325,2,679,512,189,142,318,353,214,1554,250,409,651,10,768,26,9,82,387,151,3291,111,66,9,817,1877,1538,31,447,150,64,255,430,214,2329,831,65,1243,203,2219,108,170,493,176,272,19,910,550,53,41,125,319,246,1687,56,223,1052,1,54,6,560,1354,2918,284,8,912,204,5,116,1180",
        "110,2,182,42,162,902,12,43,679,126,104,527,401,172,1160,142,163,304,31,28,165,142,250,1025,127,1198,288,317,42,370,222,39,1212,1373,356,52,565,1160,1229,63,373,107,940,21,871,402,974,472,43,364,305,4171,42,664,128,961,683,216,67,379,145,232,773,420,151,1294,1292,820,800,127,729,45,3241,2,687,409,127,99,193,1452,86,15,1011,172,19,951,712,154,5495,444,34,20,8,71,51,108,161,17,528,521,95,373,21,22,436,389,11,712,18,278,815,398,1238,7,343,2098,182,316,1520,366,102,654,737,312,207,87,2208,305",
        "932,198,730,9,396,21,893,877,58,182,221,253,54,3,1218,1034,98,120,43,29,411,889,2538,42,44,3418,485,781,4364,882,787,10,236,441,38,352,903,548,278,164,46,209,838,35,770,786,3106,560,97,114,767,747,1233,130,209,153,246,12,498,113,1216,302,304,537,40,122,18,123,1182,326,51,13,737,55,431,106,42,129,905,2292,626,239,1180,141,94,3,127,1062,284,17,37,3,338,1131,101,13,530,923,6,176,107,296,219,50,1630,318,71,563,1103,306,96,583,733,3537,84,69,223,10,101,1016,693,1104,350,312,84,137,60,70",
        "246,421,628,1,1162,777,600,437,85,536,545,501,1061,220,317,27,39,26,51,0,496,668,350,20,268,126,868,248,337,584,380,10,23,150,13,25,2724,482,319,18,27,313,227,382,373,179,349,4045,179,321,194,357,1169,610,185,4017,16,51,352,1079,84,757,958,131,600,32,12,1499,535,147,568,0,7,76,37,470,3,1367,74,1311,977,5584,35,1018,65,251,1087,204,332,115,611,4,356,64,69,1,136,8,74,226,63,670,526,8,8,4,4763,81,21,0,85,4540,705,85,176,112,152,6,275,15,629,1,115,248,250,248,278,1373",
        "395,3,1138,279,55,111,5,821,886,198,11,446,706,311,218,125,1100,13,1564,547,213,159,556,377,44,407,6,919,723,115,35,55,54,2186,322,38,3183,201,5687,22,185,1131,40,1202,715,285,1792,460,15,33,365,500,48,266,770,248,627,1096,8,2356,68,834,702,280,68,659,212,44,499,469,179,504,483,84,225,863,376,280,5,1065,155,313,1169,15,1149,153,470,820,32,162,2540,133,493,817,735,7,95,132,5,235,88,1430,238,228,52,360,60,1058,32,141,89,325,594,1489,545,9,4,312,873,759,237,3,631,1432,52,7,53,530",
        "425,213,357,79,4843,207,14,147,115,247,791,8,67,815,16,94,16,346,158,143,504,64,88,362,111,33,1,2,109,39,101,59,926,213,345,62,108,395,2,9,2270,0,703,325,16,48,10,8,1082,6416,178,419,98,136,9,20,353,496,290,257,756,28,2345,248,1256,70,2,14,344,492,131,128,847,574,1,326,228,1958,714,888,3,2,537,122,4279,95,41,302,98,872,3525,502,63,120,186,7,579,39,48,550,85,23,355,512,209,463,9,3311,1,279,8,1017,40,99,13,6084,225,89,182,86,3,2196,51,108,133,134,0,733",
        "2211,228,179,159,540,2109,32,91,0,180,95,123,162,229,3495,13,0,343,0,498,79,4,22,0,0,8,16,0,1455,6910,389,1,374,473,1511,106,80,198,83,0,232,0,223,86,29,219,177,18,46,69,0,364,497,2042,232,531,105,20,953,73,298,714,0,1429,10,25,81,57,417,373,4367,80,71,0,571,784,32,142,0,691,216,0,42,3133,75,4406,1475,16,0,181,183,84,151,85,253,119,37,0,0,359,129,53,74,85,482,2044,798,440,5,195,6581,1,597,8,3193,51,19,1088,0,81,0,71,25,3,14,9,221,0",
    )
)


def _wrapped(dtype: torch.dtype, row: tuple[int, ...] = ROW) -> tuple[EPGemma4MoELayer, EPGemma4MoELayer]:
    """One Gemma 4 expert container wrapped twice, contiguous and placed, off the same drawn weights."""
    torch.manual_seed(0)
    experts = _gemma4_experts().to(dtype)
    for parameter in experts.parameters():
        nn.init.normal_(parameter, std=0.2)
    config = single_process_ep_config(E, experts_fsdp_managed=False)
    contiguous = EPGemma4MoELayer(copy.deepcopy(experts), config).cpu()
    placed = EPGemma4MoELayer(copy.deepcopy(experts), config).cpu()
    placed.apply_placement(ExpertPlacement(row, 1), None)
    return contiguous, placed


def _forward_and_backward(layer, args, cotangent=None):
    tokens = args[0].clone().requires_grad_(True)
    weights = args[2].clone().requires_grad_(True)
    output = layer(tokens, args[1], weights)
    if cotangent is None:
        cotangent = torch.randn(output.shape, dtype=output.dtype, generator=torch.Generator().manual_seed(5))
    output.backward(cotangent)
    return output, tokens.grad, weights.grad, cotangent


def _load(position: str):
    """Hot first experts, as the census reads Gemma's routers: a few experts carry most of a layer's rows."""
    generator = torch.Generator().manual_seed(7 if position == "a" else 8)
    return (torch.rand(128, generator=generator) ** 4 * 1000).tolist()


def test_place_greedily_is_a_permutation_and_balances_the_heavy_cluster():
    """The busiest expert goes to the lightest rank: [8,7,1,1 | 1,1,1,1] (17 against 4) becomes 11 against 10."""
    loads = [8, 7, 1, 1, 1, 1, 1, 1]
    row = place_greedily(loads, 2)
    assert row == (0, 3, 5, 7, 1, 2, 4, 6)
    assert block_totals(row, loads, 2) == [11, 10]
    assert block_totals(range(8), loads, 2) == [17, 4]


def test_place_greedily_refuses_an_expert_count_the_ranks_do_not_divide():
    with pytest.raises(ValueError, match="must divide"):
        place_greedily([1, 1, 1], 2)


@pytest.mark.parametrize("loads", [[0.0] * E, [1.0, 1.0, 1.0, 1000.0, 1.0, 1.0, 1.0, 1.0]])
def test_degenerate_loads_still_place_each_expert_once(loads):
    assert sorted(place_greedily(loads, 2)) == list(range(E))


def test_matching_blocks_keeps_each_layers_busiest_rank_and_levels_the_sum_over_layers():
    """Gemma's census: the fit alone leaves rank 0 the busiest in most layers (1.14 of the mean over 30 layers against
    1.10 contiguous); handing each layer's blocks to ranks by the load carried flattens the sum at no cost to a layer."""
    ep, layers = 8, 30
    carried, greedy_total, matched_total = [0.0] * ep, [0.0] * ep, [0.0] * ep
    for layer in range(layers):
        counts = _load("a") if layer % 2 else _load("b")
        counts = [value * (1 + 0.1 * ((layer * 7 + expert) % 5)) for expert, value in enumerate(counts)]
        row = place_greedily(counts, ep)
        matched = match_blocks_to_ranks(row, counts, carried)
        assert sorted(matched) == list(range(128))
        greedy_blocks, matched_blocks = block_totals(row, counts, ep), block_totals(matched, counts, ep)
        assert max(matched_blocks) == pytest.approx(max(greedy_blocks)), "a layer's busiest rank must not move"
        assert sorted(matched_blocks) == pytest.approx(sorted(greedy_blocks))
        greedy_total = [a + b for a, b in zip(greedy_total, greedy_blocks, strict=True)]
        matched_total = [a + b for a, b in zip(matched_total, matched_blocks, strict=True)]
    assert max(matched_total) / (sum(matched_total) / ep) < max(greedy_total) / (sum(greedy_total) / ep)
    assert max(matched_total) / (sum(matched_total) / ep) < 1.02
    assert carried == pytest.approx(matched_total)


def test_place_keeping_rows_keeps_every_expert_in_its_own_local_row():
    """Expert ``e`` lands in row ``e % per`` of some rank, one expert of each class a rank, so the stochastic rounding
    noise keyed by the local offset is the contiguous layout's."""
    loads = [float((index * 37) % 11) ** 2 for index in range(64)]
    row = place_keeping_rows(loads, 4)
    per = 16
    assert sorted(row) == list(range(64))
    assert all(row[rank * per + local] % per == local for rank in range(4) for local in range(per))
    assert all(len({row[rank * per + local] // per for rank in range(4)}) == 4 for local in range(per))


def test_place_keeping_rows_balances_the_heavy_cluster_and_is_deterministic():
    loads = [8, 7, 1, 1, 1, 1, 1, 1]
    row = place_keeping_rows(loads, 2)
    assert row == place_keeping_rows(loads, 2)
    assert max(block_totals(row, loads, 2)) < max(block_totals(range(8), loads, 2))
    assert [row[rank * 4 + local] % 4 for rank in range(2) for local in range(4)] == [0, 1, 2, 3, 0, 1, 2, 3]


def test_place_keeping_rows_matches_or_beats_the_greedy_fit_on_a_skewed_layer():
    generator = torch.Generator().manual_seed(3)
    loads = (torch.rand(128, generator=generator) ** 4 * 1000).tolist()

    def busiest(row):
        totals = block_totals(row, loads, 8)
        return max(totals) / (sum(totals) / 8)

    assert busiest(place_keeping_rows(loads, 8)) <= busiest(place_greedily(loads, 8)) * 1.1
    assert busiest(place_keeping_rows(loads, 8)) < busiest(tuple(range(128)))


def test_place_keeping_rows_refuses_an_expert_count_the_ranks_do_not_divide():
    with pytest.raises(ValueError, match="must divide"):
        place_keeping_rows([1, 1, 1], 2)


def test_matching_blocks_keeps_every_experts_local_row():
    counts = [float((index * 13) % 7 + 1) for index in range(64)]
    row = place_keeping_rows(counts, 4)
    matched = match_blocks_to_ranks(row, counts, [3.0, 0.0, 1.0, 2.0])
    assert all(matched[rank * 16 + local] % 16 == local for rank in range(4) for local in range(16))


def test_matching_blocks_is_deterministic_and_ties_go_to_the_lower_rank():
    counts = [1.0] * 16
    row = place_greedily(counts, 4)
    first, second = match_blocks_to_ranks(row, counts, [0.0] * 4), match_blocks_to_ranks(row, counts, [0.0] * 4)
    assert first == second == row


def test_expert_placement_maps_ids_to_slots_and_back():
    placement = ExpertPlacement((0, 3, 5, 7, 1, 2, 4, 6), 2)
    ids = torch.tensor([[1, 2, 4], [6, 0, 7]])
    assert placement.slot_ids(ids).tolist() == [[4, 5, 6], [7, 0, 3]]
    assert placement.local_rows(0) == (0, 3, 5, 7)
    assert placement.local_rows(4) == (1, 2, 4, 6)
    inverse = placement.inverse()
    assert inverse.slot_ids(placement.slot_ids(ids)).tolist() == ids.tolist()
    assert placement.canonical_order().tolist() == [0, 4, 5, 1, 6, 2, 7, 3]


def test_a_minus_one_id_stays_minus_one():
    """DeepEP drops an assignment routed to -1; an index read would wrap it onto the last slot."""
    placement = ExpertPlacement(ROW, 1)
    assert placement.slot_ids(torch.tensor([[-1, 0, 7]])).tolist() == [[-1, 7, 0]]


@pytest.mark.parametrize("row", [(0, 1, 2, 3, 4, 5, 6, 6), ROW + (E,)])
def test_invalid_rows_are_refused(row):
    with pytest.raises(ValueError, match="permute"):
        ExpertPlacement(row, 2)


# --- the memory plan ---------------------------------------------------------------------------------------------


def _reading(**fields) -> MemoryReading:
    """The r3 head at 8192x1 on an H200 (S1 sweep: 107.197 GiB reserved of 139.81), with the static
    state derived from the bank sizes (24 GiB), the allocator's outside share at 3.5 GiB and the move's 4 x 127 MB."""
    defaults = {
        "total": int(139.81 * GIB),
        "peak_reserved": int(107.197 * GIB),
        "external": int(3.5 * GIB),
        "static": 24 * GIB,
        "exchange": 4 * 126_877_696,
        "tokens_seen": 8192,
        "tokens_declared": 8192,
    }
    return MemoryReading(**{**defaults, **fields})


def test_the_gemma_bank_arithmetic_behind_the_exchange_term():
    """16 experts a rank, hidden 2816, expert width 704: the gate_up bank is 126,877,696 bytes in bf16."""
    assert 16 * 2816 * (2 * 704) * 2 == 126_877_696
    assert 16 * 704 * 2816 * 2 == 63_438_848


def _census_routes(counts, seed, top_k=8):
    """One 8192-token forward whose per expert route counts are ``counts``: every expert id repeated as often as it
    is routed, dealt into tokens by one seeded shuffle, so the marginals are the census's and the joint is fixed."""
    pool = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    order = torch.randperm(pool.numel(), generator=torch.Generator().manual_seed(seed))
    return pool[order].view(-1, top_k)


def _recv_rows(routes, block):
    """The rows a rank holding ``block`` receives: DeepEP's shape, one row a token and destination rank, so a rank
    receives a token once however many of its experts it holds."""
    return int(torch.isin(routes, torch.tensor(block)).any(dim=1).sum())


def test_the_keeping_rows_fit_on_the_census_counts_flattens_the_busiest_rank_and_stays_far_under_capacity():
    """K6, the fit at warm up 4 changing dropped tokens or capacity: ``block_totals`` on the census counts at 8192
    tokens, contiguous against the keeping rows fit with its blocks matched over layers (the tip's own fit). The
    contiguous layout reads 1.62 of the mean on its busiest rank over the 30 layers (the launch itself read 1.558);
    the fit falls to 1.02 (the launch read 1.112), and every rank's placed recv rows stay far under
    ``ep_dispatch_capacity(8192)``, so the fit moves loads toward uniform and no rank approaches a drop."""
    ep, tokens, top_k = 8, 8192, 8
    capacity = ep_dispatch_capacity(tokens)
    assert capacity == tokens, "the 8192x1 head's arena is aligned already"
    carried = [0.0] * ep
    stock_ratios, placed_ratios, stock_recv, placed_recv = [], [], [], []
    for layer, counts in enumerate(CENSUS_LAYERS):
        assert sum(counts) == tokens * top_k, layer
        row = match_blocks_to_ranks(place_keeping_rows(counts, ep), counts, carried)
        assert sorted(row) == list(range(len(counts)))
        stock = block_totals(range(len(counts)), counts, ep)
        placed = block_totals(row, counts, ep)
        stock_ratios.append(max(stock) / (sum(stock) / ep))
        placed_ratios.append(max(placed) / (sum(placed) / ep))
        routes = _census_routes(counts, seed=layer)
        per = len(counts) // ep
        stock_recv += [_recv_rows(routes, range(rank * per, (rank + 1) * per)) for rank in range(ep)]
        placed_recv += [_recv_rows(routes, row[rank * per : (rank + 1) * per]) for rank in range(ep)]
    stock_mean = sum(stock_ratios) / len(stock_ratios)
    placed_mean = sum(placed_ratios) / len(placed_ratios)
    print(
        f"PLACEMENT_CENSUS busiest rank load over mean, mean over 30 layers: contiguous {stock_mean:.4f}, "
        f"placed {placed_mean:.4f}; recv rows of 8192: contiguous max {max(stock_recv)}, placed max {max(placed_recv)}"
    )
    assert 1.55 < stock_mean < 1.70, "the contiguous census skew the fit is meant to remove is gone"
    assert placed_mean < 1.10, "the keeping rows fit no longer flattens the busiest rank"
    assert placed_mean < stock_mean - 0.4
    assert max(stock_recv) > 0.85 * capacity, "the contiguous hot rank no longer sits near the capacity"
    assert max(placed_recv) < 0.75 * capacity, "a placed rank approaches the dispatch capacity: a drop"


def test_the_plan_admits_the_8192x1_head_with_room_to_spare():
    ok, predicted, limit, why = placement_memory_plan(_reading(), 100.0, 100.0)
    assert ok and not why
    assert limit == int(139.81 * GIB) * CAPACITY_PERCENT // 100
    assert predicted == _reading().peak_reserved + _reading().external + _reading().exchange


def test_the_plan_prices_the_load_a_rank_gains_by_the_activations():
    """The greedy fit alone moves rank 0 from 1.00 to 1.138 of the mean total: +13.8 percent of the load proportional
    activation, 83.2 GiB here, 11.5 GiB. The matched fit stays within 3 percent."""
    flat = placement_memory_plan(_reading(), 100.0, 100.0)[1]
    greedy = placement_memory_plan(_reading(), 100.0, 113.8)[1]
    matched = placement_memory_plan(_reading(), 100.0, 102.7)[1]
    assert greedy - flat == pytest.approx(0.138 * (107.197 * GIB - 24 * GIB), rel=1e-3)
    assert matched - flat == pytest.approx(0.027 * (107.197 * GIB - 24 * GIB), rel=1e-3)
    assert placement_memory_plan(_reading(), 100.0, 90.0)[1] == flat, "a rank that sheds load predicts no saving"


def test_the_plan_refuses_where_the_warm_up_peak_is_already_near_the_card():
    ok, predicted, limit, why = placement_memory_plan(_reading(peak_reserved=int(130 * GIB)), 100.0, 100.0)
    assert not ok and predicted >= limit and "limit" in why


def test_the_plan_scales_the_activations_to_the_forward_the_run_may_carry():
    """The warm-up saw 1,024 token forwards of a run that declares 8,192: nothing the warm-up measured bounds that."""
    ok, _, _, _ = placement_memory_plan(_reading(tokens_seen=1024), 100.0, 100.0)
    assert not ok
    shorter = _reading(peak_reserved=58 * GIB, tokens_seen=4096)
    ok, predicted, _, _ = placement_memory_plan(shorter, 100.0, 100.0)
    assert ok and predicted == 58 * GIB + (58 - 24) * GIB + shorter.external + shorter.exchange
    assert placement_memory_plan(_reading(tokens_seen=16384), 100.0, 100.0)[0], "a longer warm-up never shrinks it"


@pytest.mark.parametrize(
    "fields",
    [
        {"total": 0},
        {"peak_reserved": 0},
        {"tokens_declared": 0},
        {"tokens_seen": 0},
    ],
)
def test_the_plan_refuses_what_it_cannot_measure(fields):
    ok, _predicted, _limit, why = placement_memory_plan(_reading(**fields), 100.0, 100.0)
    assert not ok and why


@pytest.mark.parametrize("stock,placed", [(0.0, 1.0), (-1.0, 1.0), (1.0, -1.0)])
def test_the_plan_refuses_a_missing_load_record(stock, placed):
    assert not placement_memory_plan(_reading(), stock, placed)[0]


def test_the_plan_never_falls_as_any_input_grows():
    base = placement_memory_plan(_reading(), 100.0, 100.0)[1]
    for growth in (
        {"peak_reserved": int(108 * GIB)},
        {"external": int(5 * GIB)},
        {"exchange": GIB},
        {"tokens_seen": 4096},
    ):
        assert placement_memory_plan(_reading(**growth), 100.0, 100.0)[1] >= base, growth


def test_the_declared_forward_is_the_padded_row_length_times_its_rows():
    trainer = SimpleNamespace(
        args=SimpleNamespace(per_device_train_batch_size=1, pad_to_multiple_of=None, max_length=8192),
        FORWARD_ROWS_PER_EXAMPLE=1,
        declared_row_length=lambda *_: 8192,
        _ep_placement_tokens_seen=0,
    )
    assert ExpertPlacementMixin._declared_forward_tokens(trainer) == 8192
    trainer.args = SimpleNamespace(per_device_train_batch_size=3, pad_to_multiple_of=8, max_length=8191)
    trainer.FORWARD_ROWS_PER_EXAMPLE = 2
    trainer.declared_row_length = lambda *_: 8191
    assert ExpertPlacementMixin._declared_forward_tokens(trainer) == 8192 * 3 * 2
    trainer.declared_row_length = lambda *_: None
    assert ExpertPlacementMixin._declared_forward_tokens(trainer) == 0


def test_the_trainer_counts_the_largest_warm_up_forward_and_fits_after_the_window():
    fitted = []
    trainer = SimpleNamespace(
        state=SimpleNamespace(global_step=3),
        _ep_placement_fit_at=None,
        _ep_placement_tokens_seen=0,
        _ep_placement_finalized=False,
        _finish_expert_placement=lambda config, inputs: fitted.append(trainer.state.global_step),
    )
    config = SimpleNamespace(warmup_placement_steps=4)
    advance = ExpertPlacementMixin._advance_expert_placement
    for step, tokens in ((3, 1024), (4, 8192), (5, 512), (6, 8192)):
        trainer.state.global_step = step
        advance(trainer, config, {"input_ids": torch.zeros(1, tokens, dtype=torch.long)})
    assert trainer._ep_placement_fit_at == 7 and trainer._ep_placement_tokens_seen == 8192 and not fitted
    trainer.state.global_step = 7
    advance(trainer, config, {"input_ids": torch.zeros(1, 4, dtype=torch.long)})
    assert fitted == [7] and trainer._ep_placement_finalized
    assert trainer._ep_placement_tokens_seen == 8192, "the forward that decides is not a warm-up forward"


def test_inputs_with_no_token_tensor_count_nothing():
    trainer = SimpleNamespace(
        state=SimpleNamespace(global_step=0), _ep_placement_fit_at=None, _ep_placement_tokens_seen=0
    )
    ExpertPlacementMixin._advance_expert_placement(trainer, SimpleNamespace(warmup_placement_steps=2), {"x": 1})
    ExpertPlacementMixin._advance_expert_placement(trainer, SimpleNamespace(warmup_placement_steps=2), object())
    assert trainer._ep_placement_tokens_seen == 0


# --- the switch --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("raw,expected", [(None, 0), ("", 0), ("0", 0), ("4", 4), ("-3", 0), ("four", 0), (" 2 ", 2)])
def test_the_warmup_switch_reads_a_count_and_is_off_otherwise(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(ENV_WARMUP, raising=False)
    else:
        monkeypatch.setenv(ENV_WARMUP, raw)
    assert placement_warmup_steps() == expected


def test_the_switch_is_a_rank_uniform_setting(monkeypatch):
    monkeypatch.setenv(ENV_WARMUP, "4")
    assert rank_uniform_settings()["HALO_EP_PLACEMENT_WARMUP"] == 4


def test_with_the_switch_off_a_forward_records_nothing_and_remaps_nothing():
    contiguous, _ = _wrapped(torch.float32)
    assert contiguous.ep_config.warmup_placement_steps == 0
    contiguous(*_experts_inputs(torch.float32))
    assert contiguous._placement is None and contiguous._placement_loads is None


# --- the layer under a permutation --------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", list(_DTYPE_IDS), ids=lambda d: _DTYPE_IDS[d])
def test_placed_gemma_matches_contiguous_within_the_sum_order_band(dtype):
    """Top k 3 sums three expert outputs per token and a placement reorders those summands only (one rank here, so
    only the order inside it; the cross rank grouping is the two rank test). Output, input gradient, routed weight
    gradient and every expert gradient, mapped back to ids, agree within the band; a moved expert would not."""
    contiguous, placed = _wrapped(dtype)
    args = _experts_inputs(dtype)
    expected, expected_dx, expected_dw, cotangent = _forward_and_backward(contiguous, args)
    actual, actual_dx, actual_dw, _ = _forward_and_backward(placed, args, cotangent)

    assert expected.abs().max().item() > 1e-2, "the output is ~zero, nothing was compared"

    def relative(got, want):
        return ((got - want).abs().max() / want.abs().max()).item()

    for name, got, want in (
        ("output", actual, expected),
        ("input gradient", actual_dx, expected_dx),
        ("routed weight gradient", actual_dw, expected_dw),
    ):
        assert relative(got, want) <= _BAND[dtype], name
    placed_params = dict(placed.named_parameters())
    rows = torch.tensor(ROW)
    for name, param in contiguous.expert_named_params():
        got = placed_params[name].grad
        assert got is not None and param.grad is not None, name
        assert relative(got, param.grad[rows]) <= _BAND[dtype], name
        # Anti vacuity: the permutation moved the rows, so a comparison that skips the map must disagree.
        assert relative(got, param.grad) > 1e3 * _BAND[dtype], name


def test_the_load_record_sees_routed_ids_and_dispatch_sees_slots():
    """The whole seam: the router's own ids stay with the balancing counter, DeepEP receives their slots."""
    _contiguous, placed = _wrapped(torch.float64)
    seen: dict[str, torch.Tensor] = {}

    def record_dispatch(x, topk_idx, topk_weights, *, owner):
        seen["slots"] = topk_idx.clone()
        return x, topk_idx, topk_weights, None, None

    def record_load(indices):
        seen["routed"] = indices.clone()

    placed.dispatcher.dispatch = record_dispatch
    placed._record_expert_load = record_load
    placed.dispatcher.combine = lambda output, weights, handle, *, owner: output
    placed(*_experts_inputs(torch.float64))
    assert "slots" in seen and "routed" in seen, "the forward did not reach the dispatch or the load record"
    assert not torch.equal(seen["slots"], seen["routed"]), "the placement did not move any routed id"
    assert torch.equal(torch.tensor(ROW)[seen["slots"]], seen["routed"])


def test_the_warmup_counts_the_routed_ids():
    config = single_process_ep_config(E, experts_fsdp_managed=False)
    config.warmup_placement_steps = 1
    torch.manual_seed(0)
    layer = EPGemma4MoELayer(_gemma4_experts().to(torch.float32), config).cpu()
    args = _experts_inputs(torch.float32)
    layer(*args)
    assert layer._placement is None, "the warm-up keeps the contiguous layout until the fit"
    expected = torch.bincount(args[1].flatten(), minlength=E).float()
    assert torch.equal(layer._placement_loads, expected)
    layer(*args)
    assert torch.equal(layer._placement_loads, 2 * expected)


def test_a_forward_without_grad_is_not_counted():
    config = single_process_ep_config(E, experts_fsdp_managed=False)
    config.warmup_placement_steps = 1
    layer = EPGemma4MoELayer(_gemma4_experts().to(torch.float32), config).cpu()
    with torch.no_grad():
        layer(*_experts_inputs(torch.float32))
    assert layer._placement_loads is None


def test_a_layer_with_unplaceable_rows_names_why():
    _, placed = _wrapped(torch.float32)
    placed._placement = None
    _tensors, _schema, blocker = placed.expert_rows_to_move(None)
    assert blocker == ""
    placed.gate_up_proj.grad = torch.zeros_like(placed.gate_up_proj)
    assert "holds a gradient" in placed.expert_rows_to_move(None)[2]
    placed.gate_up_proj.grad = None
    placed.expert_tp_size = 2
    assert "tensor parallel" in placed.expert_rows_to_move(None)[2]


# --- what a checkpoint addresses ------------------------------------------------------------------------------------


def test_every_export_writes_experts_in_id_order_whatever_the_layout():
    """One process holds every expert, so the gather, the sharded save and the canonical shard must all hand back the
    contiguous tensors, by the slot map, not by the order the rows now sit in."""
    contiguous, placed = _wrapped(torch.float32)
    rows = torch.tensor(ROW)
    for name, param in contiguous.expert_named_params():
        assert not torch.equal(placed.get_parameter(name), param), "the placement must have moved the rows"
        assert torch.equal(placed.get_parameter(name), param[rows])
        torch.testing.assert_close(placed.canonical_expert_shard(placed.get_parameter(name).detach()), param.detach())

    expected = contiguous.gather_layer_state_dict("moe")
    saved = placed.gather_layer_state_dict("moe")
    assert saved.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(saved[key], expected[key], rtol=0, atol=0, msg=key)

    shard = _rank_shard(nn.ModuleDict({"moe": placed}), [("moe", placed)], 0, keep_live_dtype=True)
    for name, param in contiguous.expert_named_params():
        torch.testing.assert_close(shard[f"moe.{name}{EP_SHARD_KEY_INFIX}0"], param.detach(), rtol=0, atol=0)


def test_an_unplaced_layer_exports_exactly_what_it_held():
    contiguous, _ = _wrapped(torch.float32)
    for _name, param in contiguous.expert_named_params():
        assert contiguous.canonical_expert_shard(param.detach()) is not None
        assert torch.equal(contiguous.canonical_expert_shard(param.detach()), param.detach())
    shard = _rank_shard(nn.ModuleDict({"moe": contiguous}), [("moe", contiguous)], 0, keep_live_dtype=True)
    for name, param in contiguous.expert_named_params():
        assert torch.equal(shard[f"moe.{name}{EP_SHARD_KEY_INFIX}0"], param.detach())


# --- the row exchange itself, on gloo ranks (K2) -----------------------------------------------------------------------

_EXCHANGE = {"experts": 128, "per": 16, "world": 8, "width": 64}


def _exchange_rows():
    """Three rows at the Gemma bank shape (128 experts, 16 a rank at EP8): a full rotation, where every rank sends
    its whole block on and receives one; a pair swap that leaves six ranks sending and receiving nothing; and the
    tip's own fit on a census layer's loads, whose rank pairs and splits are uneven."""
    rotation = tuple(
        expert
        for rank in range(_EXCHANGE["world"])
        for expert in range(((rank + 1) % 8) * 16, ((rank + 1) % 8) * 16 + 16)
    )
    swap = tuple(range(16, 32)) + tuple(range(16)) + tuple(range(32, 128))
    counts = CENSUS_LAYERS[0]
    fit = match_blocks_to_ranks(place_keeping_rows(counts, _EXCHANGE["world"]), counts, [0.0] * _EXCHANGE["world"])
    return {"rotate": rotation, "swap": swap, "fit": fit}


def _exchange_worker(rank, rendezvous, rows, out):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=_EXCHANGE["world"],
        init_method=f"file://{rendezvous}",
        timeout=timedelta(seconds=120),
    )
    try:
        per, experts, width = _EXCHANGE["per"], _EXCHANGE["experts"], _EXCHANGE["width"]
        generator = torch.Generator().manual_seed(0)
        full = torch.randn(experts, width, dtype=torch.bfloat16, generator=generator)
        assert full.abs().max().item() > 0.1, "the bank is ~zero, nothing was compared"
        report = {}
        for name, row in rows.items():
            placement = ExpertPlacement(row, _EXCHANGE["world"])
            block = full[rank * per : (rank + 1) * per].clone()
            moved = placement.exchange(block, rank * per, dist.group.WORLD)
            expected = full[torch.tensor(row[rank * per : (rank + 1) * per])]
            max_abs = (moved.float() - expected.float()).abs().max().item()
            assert moved.dtype == torch.bfloat16 and torch.equal(moved, expected), (name, rank, max_abs)
            if name == "rotate":
                assert not torch.equal(expected, block), "a rotation left this rank its own block"
            if name == "swap" and rank >= 2:
                assert torch.equal(expected, block), "a rank that sends and receives nothing was moved"
            report[name] = {
                "bit_equal": True,
                "max_abs_error": max_abs,
                "block_changed": not torch.equal(expected, block),
            }
        changed = [report[name]["block_changed"] for name in rows]
        gathered = [None] * _EXCHANGE["world"]
        dist.all_gather_object(gathered, changed)
        if rank == 0:
            Path(out).write_text(json.dumps({"report": report, "changed": gathered}))
    finally:
        dist.destroy_process_group()


def test_exchange_at_the_gemma_bank_shape_moves_every_row_bit_exactly_on_gloo(tmp_path):
    """K2, the move itself: ``ExpertPlacement.exchange`` at the Gemma bank shape (16 rows a rank, bf16, reduced
    width) on gloo ranks, every rank pair, including ranks that send and receive nothing. Every moved row must equal
    the reference permutation bit for bit: a mis mapped row, a dropped row or a row written to the wrong optimizer
    slot fails the equality exactly, and the rotation, the swap and the fit cover the even and uneven splits."""
    rows = _exchange_rows()
    assert all(sorted(row) == list(range(_EXCHANGE["experts"])) for row in rows.values())
    assert rows["rotate"] != rows["swap"] and rows["fit"] != tuple(range(128)), "the fit row moved nothing"
    single = ExpertPlacement(tuple(reversed(range(8))), 1).exchange(
        torch.arange(8, dtype=torch.bfloat16).view(8, 1), 0, None
    )
    assert torch.equal(single.flatten(), torch.arange(7, -1, -1, dtype=torch.bfloat16)), "the one rank path permutes"
    out = tmp_path / "exchange.json"
    spawn(_exchange_worker, args=(tmp_path / "rendezvous", rows, str(out)), nprocs=_EXCHANGE["world"])
    table = json.loads(out.read_text())
    for name, row in table["report"].items():
        assert row["bit_equal"] and row["max_abs_error"] == 0.0, name
    per_row = dict(zip(rows, zip(*table["changed"], strict=True), strict=True))
    for name, changed in per_row.items():
        print(
            f"PLACEMENT_EXCHANGE {name}: bit equal on every rank, max abs error 0.0, ranks whose block moved {sum(changed)}/8"
        )
    assert sum(per_row["rotate"]) == 8, "the rotation left a rank its own block"
    assert sum(per_row["swap"]) == 2, "the swap moved more than the pair that traded blocks"
    assert sum(per_row["fit"]) >= 6, "the fit moved too little to test the uneven splits"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
