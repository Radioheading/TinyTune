// gpustat: GPU frequency / residency / power sampler for Apple Silicon, no root. Reads IOReport (the private libIOReport the system's own
// tools use): "GPU Stats / GPU Performance States" (per-P-state residency) and "Energy Model" (GPU / CPU energy), plus the DVFS frequency
// table the kernel publishes in the IORegistry (pmgr "voltage-states*"). Own code, no third-party package; nothing is installed.
//
//   gpustat [--interval 0.5] [--count N | --seconds S] [--header] [--raw] [--dump] [--tag TEXT]
//     one line per interval:  HH:MM:SS.mmm  gpu_mhz=<residency-weighted average over the ACTIVE states>  top_pct=<% of the interval in the top P-state>
//                             idle_pct=<% in OFF / IDLE>  gpu_w=<W>  cpu_w=<W>  [ane_w= dram_w= pkg_w= when present]
//     --dump  list every channel of the groups we read (name, unit, states) and the pmgr frequency tables, then exit (what this machine offers)
//     --raw   also print per-state residency percentages
//   Build: tools/gpustat.sh build   (xcrun clang -framework Foundation -framework IOKit -lIOReport)
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <getopt.h>
#include <math.h>
#include <mach/mach_time.h>
#include <alloca.h>
#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <sys/time.h>

typedef struct IOReportSubscription *IOReportSubscriptionRef;
typedef CFDictionaryRef IOReportSampleRef;
extern CFMutableDictionaryRef IOReportCopyChannelsInGroup(CFStringRef group, CFStringRef subgroup, uint64_t a, uint64_t b, uint64_t c);
extern void IOReportMergeChannels(CFMutableDictionaryRef a, CFMutableDictionaryRef b, CFTypeRef unused);
extern IOReportSubscriptionRef IOReportCreateSubscription(void *a, CFMutableDictionaryRef desired, CFMutableDictionaryRef *subbed, uint64_t channelId, CFTypeRef b);
extern CFMutableDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef s, CFMutableDictionaryRef subbed, CFTypeRef a);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef prev, CFDictionaryRef cur, CFTypeRef a);
extern void IOReportIterate(CFDictionaryRef samples, int (^cb)(IOReportSampleRef ch));
extern CFStringRef IOReportChannelGetGroup(IOReportSampleRef ch);
extern CFStringRef IOReportChannelGetSubGroup(IOReportSampleRef ch);
extern CFStringRef IOReportChannelGetChannelName(IOReportSampleRef ch);
extern CFStringRef IOReportChannelGetUnitLabel(IOReportSampleRef ch);
extern int IOReportChannelGetFormat(IOReportSampleRef ch);
extern int64_t IOReportSimpleGetIntegerValue(IOReportSampleRef ch, int idx);
extern int IOReportStateGetCount(IOReportSampleRef ch);
extern CFStringRef IOReportStateGetNameForIndex(IOReportSampleRef ch, int idx);
extern int64_t IOReportStateGetResidency(IOReportSampleRef ch, int idx);

// ---- die temperatures: the PMU "tdie*" sensors, read through the HID event system (also private, also no root). tdev* / tcal / battery are skipped
// (tdev reports a -9200 sentinel here). Read every 2nd sample at most (each read of 30 services costs ~ a millisecond).
typedef struct __IOHIDEvent *IOHIDEventRef;
typedef struct __IOHIDEventSystemClient *HidClientRef;
typedef struct __IOHIDServiceClient *HidServiceRef;
extern HidClientRef IOHIDEventSystemClientCreate(CFAllocatorRef);
extern int IOHIDEventSystemClientSetMatching(HidClientRef, CFDictionaryRef);
extern CFArrayRef IOHIDEventSystemClientCopyServices(HidClientRef);
extern IOHIDEventRef IOHIDServiceClientCopyEvent(HidServiceRef, int64_t, int32_t, int64_t);
extern CFTypeRef IOHIDServiceClientCopyProperty(HidServiceRef, CFStringRef);
extern double IOHIDEventGetFloatValue(IOHIDEventRef, int32_t);
static NSMutableArray *gDieSensors = nil;  // retained HidServiceRef as id
static void initTemps(void) {
  gDieSensors = [NSMutableArray array];
  HidClientRef c = IOHIDEventSystemClientCreate(kCFAllocatorDefault);
  if (!c) return;
  NSDictionary *m = @{@"PrimaryUsagePage": @0xff00, @"PrimaryUsage": @5};
  IOHIDEventSystemClientSetMatching(c, (__bridge CFDictionaryRef)m);
  NSArray *svcs = (__bridge_transfer NSArray *)IOHIDEventSystemClientCopyServices(c);
  for (id sv in svcs) {
    NSString *name = (__bridge_transfer NSString *)IOHIDServiceClientCopyProperty((__bridge HidServiceRef)sv, CFSTR("Product"));
    if ([name hasPrefix:@"PMU tdie"]) [gDieSensors addObject:sv];
  }
}
static bool readDieTemps(double *maxC, double *avgC) {
  double mx = -1e9, sum = 0;
  int n = 0;
  for (id sv in gDieSensors) {
    IOHIDEventRef ev = IOHIDServiceClientCopyEvent((__bridge HidServiceRef)sv, 15, 0, 0);
    if (!ev) continue;
    const double t = IOHIDEventGetFloatValue(ev, 15 << 16);
    CFRelease(ev);
    if (t < -100 || t > 200) continue;
    mx = MAX(mx, t), sum += t, ++n;
  }
  if (!n) return false;
  *maxC = mx, *avgC = sum / n;
  return true;
}

static NSString *S(CFStringRef s) { return s ? (__bridge NSString *)s : @""; }

// ---- the DVFS tables: pmgr's "voltage-states<N>" properties are arrays of {uint32 freq_hz, uint32 voltage}; the GPU's has as many entries as the
// GPU performance channel has P-states. We keep all of them and pick the one whose length matches (and whose frequencies look like a GPU's).
static NSDictionary<NSString *, NSArray<NSNumber *> *> *pmgrTables(void) {
  NSMutableDictionary *out = [NSMutableDictionary dictionary];
  io_registry_entry_t e = IORegistryEntryFromPath(kIOMainPortDefault, "IODeviceTree:/arm-io/pmgr");
  if (e == MACH_PORT_NULL) return out;
  CFMutableDictionaryRef props = NULL;
  if (IORegistryEntryCreateCFProperties(e, &props, kCFAllocatorDefault, 0) == KERN_SUCCESS && props) {
    NSDictionary *d = (__bridge_transfer NSDictionary *)props;
    for (NSString *k in d) {
      if (![k hasPrefix:@"voltage-states"]) continue;
      NSData *v = d[k];
      if (![v isKindOfClass:[NSData class]] || v.length < 8 || v.length % 8) continue;
      const uint32_t *p = (const uint32_t *)v.bytes;
      NSMutableArray *f = [NSMutableArray array];
      for (NSUInteger i = 0; i < v.length / 8; ++i) [f addObject:@(p[2 * i] / 1e6)];  // MHz
      out[k] = f;
    }
  }
  IOObjectRelease(e);
  return out;
}

static double nowSeconds(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec * 1e-6;
}
static void stamp(char *buf, size_t n) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  struct tm tm;
  localtime_r(&tv.tv_sec, &tm);
  snprintf(buf, n, "%02d:%02d:%02d.%03d", tm.tm_hour, tm.tm_min, tm.tm_sec, (int)(tv.tv_usec / 1000));
}
static double joulesOf(int64_t v, NSString *unit) {  // energy channel value -> joules
  if ([unit isEqualToString:@"mJ"]) return v * 1e-3;
  if ([unit isEqualToString:@"uJ"]) return v * 1e-6;
  if ([unit isEqualToString:@"nJ"]) return v * 1e-9;
  if ([unit isEqualToString:@"J"]) return (double)v;
  return v * 1e-3;  // unknown label: assume mJ
}

int main(int argc, char **argv) {
  @autoreleasepool {
    double interval = 0.5, seconds = 0;
    long count = 0;
    bool header = false, raw = false, dump = false;
    NSString *tag = nil;
    static struct option opts[] = {{"interval", 1, 0, 'i'}, {"count", 1, 0, 'n'}, {"seconds", 1, 0, 's'}, {"header", 0, 0, 'h'}, {"raw", 0, 0, 'r'},
                                   {"dump", 0, 0, 'd'}, {"tag", 1, 0, 't'}, {0, 0, 0, 0}};
    for (int c; (c = getopt_long(argc, argv, "", opts, NULL)) != -1;) {
      if (c == 'i') interval = atof(optarg);
      else if (c == 'n') count = atol(optarg);
      else if (c == 's') seconds = atof(optarg);
      else if (c == 'h') header = true;
      else if (c == 'r') raw = true;
      else if (c == 'd') dump = true;
      else if (c == 't') tag = @(optarg);
      else return 2;
    }
    if (interval < 0.05) interval = 0.05;
    CFMutableDictionaryRef want = NULL;
    const char *groups[][2] = {{"GPU Stats", "GPU Performance States"}, {"Energy Model", NULL}};
    for (int gi = 0; gi < 2; ++gi) {
      const char **g = groups[gi];
      CFStringRef grp = CFStringCreateWithCString(NULL, g[0], kCFStringEncodingUTF8);
      CFStringRef sub = g[1] ? CFStringCreateWithCString(NULL, g[1], kCFStringEncodingUTF8) : NULL;
      CFMutableDictionaryRef ch = IOReportCopyChannelsInGroup(grp, sub, 0, 0, 0);
      if (!ch) {
        fprintf(stderr, "gpustat: IOReport group '%s' not available\n", g[0]);
        continue;
      }
      if (!want) want = ch;
      else IOReportMergeChannels(want, ch, NULL);
    }
    if (!want) {
      fprintf(stderr, "gpustat: no IOReport channels readable (libIOReport present but empty)\n");
      return 1;
    }
    CFMutableDictionaryRef subbed = NULL;
    IOReportSubscriptionRef sub = IOReportCreateSubscription(NULL, want, &subbed, 0, NULL);
    if (!sub || !subbed) {
      fprintf(stderr, "gpustat: IOReportCreateSubscription failed\n");
      return 1;
    }
    NSDictionary *tables = pmgrTables();
    initTemps();
    double tMax = NAN, tAvg = NAN;
    if (dump) {
      CFDictionaryRef s = IOReportCreateSamples(sub, subbed, NULL);
      IOReportIterate(s, ^int(IOReportSampleRef ch) {
        NSString *g = S(IOReportChannelGetGroup(ch)), *sg = S(IOReportChannelGetSubGroup(ch)), *n = S(IOReportChannelGetChannelName(ch)), *u = S(IOReportChannelGetUnitLabel(ch));
        int fmt = IOReportChannelGetFormat(ch);
        if (fmt == 2 || fmt == 3) {  // state format
          NSMutableString *st = [NSMutableString string];
          for (int i = 0; i < IOReportStateGetCount(ch); ++i) [st appendFormat:@"%@%@", i ? @"," : @"", S(IOReportStateGetNameForIndex(ch, i))];
          printf("[%s / %s] %s  unit=%s fmt=%d states(%d)=%s\n", g.UTF8String, sg.UTF8String, n.UTF8String, u.UTF8String, fmt, IOReportStateGetCount(ch), st.UTF8String);
        } else {
          printf("[%s / %s] %s  unit=%s fmt=%d value=%lld\n", g.UTF8String, sg.UTF8String, n.UTF8String, u.UTF8String, fmt, (long long)IOReportSimpleGetIntegerValue(ch, 0));
        }
        return 0;
      });
      for (NSString *k in [tables.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
        NSArray *f = tables[k];
        printf("pmgr %s: %lu entries, %.0f .. %.0f MHz: %s\n", k.UTF8String, (unsigned long)f.count, [f.firstObject doubleValue], [f.lastObject doubleValue],
               [[f componentsJoinedByString:@" "] UTF8String]);
      }
      return 0;
    }
    if (header)
      printf("# gpustat%s interval=%.2fs  columns: time gpu_mhz(residency-weighted over the active P-states; a trailing ~ = frequency mapping estimated, see GPUSTAT.md) top_pct(top P-state) idle_pct(OFF) gpu_w cpu_w p_avg(mean P index of the active time) die_c_max die_c_avg(PMU tdie sensors) [ane_w dram_w pkg_w]\n", tag ? [NSString stringWithFormat:@" tag=%@", tag].UTF8String : "", interval);
    CFDictionaryRef prev = IOReportCreateSamples(sub, subbed, NULL);
    double tPrev = nowSeconds();
    long done = 0;
    const double tEnd = seconds > 0 ? tPrev + seconds : 0;
    while (true) {
      usleep((useconds_t)(interval * 1e6));
      CFDictionaryRef cur = IOReportCreateSamples(sub, subbed, NULL);
      const double tNow = nowSeconds(), dt = tNow - tPrev;
      CFDictionaryRef delta = IOReportCreateSamplesDelta(prev, cur, NULL);
      __block double gpuMhz = NAN, topPct = NAN, idlePct = NAN, gpuW = 0, cpuW = 0, aneW = 0, dramW = 0;
      __block bool haveGpuW = false, haveCpuW = false, haveAne = false, haveDram = false, mapExact = false;
      __block double pAvg = NAN;
      __block NSMutableString *rawStr = [NSMutableString string];
      IOReportIterate(delta, ^int(IOReportSampleRef ch) {
        NSString *g = S(IOReportChannelGetGroup(ch)), *sg = S(IOReportChannelGetSubGroup(ch)), *n = S(IOReportChannelGetChannelName(ch)), *u = S(IOReportChannelGetUnitLabel(ch));
        if ([g isEqualToString:@"GPU Stats"] && [sg isEqualToString:@"GPU Performance States"] && [n isEqualToString:@"GPUPH"]) {
          const int cnt = IOReportStateGetCount(ch);
          // active states = those that are not OFF / IDLE / DOWN; the frequency table entry for state i (among the active ones) comes from the pmgr table
          NSMutableArray<NSNumber *> *idx = [NSMutableArray array];
          double total = 0;
          double *res = (double *)alloca(sizeof(double) * (size_t)cnt);
          for (int i = 0; i < cnt; ++i) {
            res[i] = (double)IOReportStateGetResidency(ch, i);
            total += res[i];
          }
          for (int i = 0; i < cnt; ++i) {
            NSString *sn = S(IOReportStateGetNameForIndex(ch, i));
            if (![sn isEqualToString:@"OFF"] && ![sn isEqualToString:@"IDLE"] && ![sn isEqualToString:@"DOWN"]) [idx addObject:@(i)];
          }
          // P-state -> MHz. The kernel's DVFS table (pmgr voltage-states9; 14-entry GPU tables {0, 338 .. 1620 MHz} on the M5 Max) does NOT have one entry per
          // IOReport P-state on this machine (15 P-states, 13 non-zero frequencies), so the mapping is an ESTIMATE there: the active P-states are spread linearly
          // over the table's non-zero frequencies (exact when the counts agree). P index and residency are exact either way.
          NSArray<NSNumber *> *freq = nil;
          mapExact = false;
          {
            NSArray<NSNumber *> *t = tables[@"voltage-states9"];
            if (!t) {
              for (NSString *k in tables) {
                NSArray<NSNumber *> *c = tables[k];
                if (c.count >= 8 && [c.lastObject doubleValue] > 300 && [c.lastObject doubleValue] < 3000 && [c[1] doubleValue] < [c.lastObject doubleValue]) t = c;
              }
            }
            NSMutableArray<NSNumber *> *nz = [NSMutableArray array];
            for (NSNumber *v in t)
              if (v.doubleValue > 100) [nz addObject:v];
            if (nz.count == idx.count) freq = nz, mapExact = true;
            else if (nz.count >= 2 && idx.count >= 2) {
              NSMutableArray<NSNumber *> *m = [NSMutableArray array];
              for (NSUInteger r = 0; r < idx.count; ++r) {
                const double pos = (double)r * (double)(nz.count - 1) / (double)(idx.count - 1);
                const NSUInteger lo = (NSUInteger)floor(pos), hi = MIN(lo + 1, nz.count - 1);
                [m addObject:@(nz[lo].doubleValue + (pos - lo) * (nz[hi].doubleValue - nz[lo].doubleValue))];
              }
              freq = m;
            }
          }
          double act = 0, wsum = 0, top = 0, off = 0, psum = 0;
          for (int i = 0; i < cnt; ++i) {
            NSString *sn = S(IOReportStateGetNameForIndex(ch, i));
            if ([sn isEqualToString:@"OFF"] || [sn isEqualToString:@"IDLE"] || [sn isEqualToString:@"DOWN"]) {
              off += res[i];
              continue;
            }
            const NSUInteger rank = [idx indexOfObject:@(i)];
            const double mhz = freq ? freq[rank].doubleValue : NAN;
            act += res[i];
            psum += res[i] * (double)(rank + 1);
            if (!isnan(mhz)) wsum += res[i] * mhz;
            if (rank + 1 == idx.count) top = res[i];
            if (raw && total > 0) [rawStr appendFormat:@" %@=%.1f%%(%.0fMHz)", sn, 100 * res[i] / total, mhz];
          }
          idlePct = total > 0 ? 100 * off / total : NAN;
          topPct = total > 0 ? 100 * top / total : NAN;
          gpuMhz = (act > 0 && freq) ? wsum / act : (freq ? 0 : NAN);
          pAvg = act > 0 ? psum / act : 0;
        } else if ([g isEqualToString:@"Energy Model"]) {
          const double w = joulesOf(IOReportSimpleGetIntegerValue(ch, 0), u) / dt;
          // exact names only: the group also lists every core / cluster / SRAM channel (the totals "CPU Energy" and "GPU Energy" already include them)
          if ([n isEqualToString:@"GPU Energy"]) gpuW += w, haveGpuW = true;
          else if ([n isEqualToString:@"CPU Energy"]) cpuW += w, haveCpuW = true;
          else if ([n isEqualToString:@"ANE"]) aneW += w, haveAne = true;
          else if ([n isEqualToString:@"DRAM"]) dramW += w, haveDram = true;
        }
        return 0;
      });
      if (done % 2 == 0 && gDieSensors.count) {
        double mx, av;
        if (readDieTemps(&mx, &av)) tMax = mx, tAvg = av;
      }
      char ts[32];
      stamp(ts, sizeof ts);
      printf("%s gpu_mhz=%s%s top_pct=%s idle_pct=%s gpu_w=%s cpu_w=%s", ts, isnan(gpuMhz) ? "n/a" : [NSString stringWithFormat:@"%.0f", gpuMhz].UTF8String, mapExact ? "" : "~",
             isnan(topPct) ? "n/a" : [NSString stringWithFormat:@"%.1f", topPct].UTF8String, isnan(idlePct) ? "n/a" : [NSString stringWithFormat:@"%.1f", idlePct].UTF8String,
             haveGpuW ? [NSString stringWithFormat:@"%.2f", gpuW].UTF8String : "n/a", haveCpuW ? [NSString stringWithFormat:@"%.2f", cpuW].UTF8String : "n/a");
      if (!isnan(pAvg)) printf(" p_avg=%.2f", pAvg);
      if (!isnan(tMax)) printf(" die_c_max=%.1f die_c_avg=%.1f", tMax, tAvg);
      if (haveAne) printf(" ane_w=%.2f", aneW);
      if (haveDram) printf(" dram_w=%.2f", dramW);
      if (haveGpuW || haveCpuW || haveAne || haveDram) printf(" pkg_w=%.2f", gpuW + cpuW + aneW + dramW);
      if (raw) printf("%s", rawStr.UTF8String);
      printf("\n");
      fflush(stdout);
      CFRelease(prev), CFRelease(delta);
      prev = cur;
      tPrev = tNow;
      ++done;
      if ((count && done >= count) || (tEnd > 0 && tNow >= tEnd)) break;
    }
    CFRelease(prev);
  }
  return 0;
}
