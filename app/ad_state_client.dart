// AdSkipper v1.3: remote config + freshness-aware /v2/state client + fail-safe switching rule.
// Deps: http, shared_preferences.  Only two URLs are baked into the APK (below); everything else is config.
import 'dart:async';
import 'dart:convert';
import 'dart:math';

import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

const kDefaultApiBase = 'https://api.example.com'; // your domain
const kConfigUrl = 'https://YOUR-GITHUB-USER.github.io/adskipper-dist/config.json';
const _kPrefsKey = 'adskipper_config_v1';

class AppConfig {
  final List<String> apiBases;
  final Duration pollInterval;
  final double staleAfterS;
  final int minBuild;
  final String? updateUrl;
  final Map<String, double> offsetS; // how far the phone trails the server, per station

  const AppConfig({
    required this.apiBases,
    this.pollInterval = const Duration(seconds: 2),
    this.staleAfterS = 10,
    this.minBuild = 0,
    this.updateUrl,
    this.offsetS = const {},
  });

  static const defaults = AppConfig(apiBases: [kDefaultApiBase]);

  factory AppConfig.fromJson(Map<String, dynamic> j) {
    final bases = (j['api_bases'] as List?)?.cast<String>().where((s) => s.startsWith('https://')).toList();
    if (bases == null || bases.isEmpty) throw const FormatException('api_bases empty');
    return AppConfig(
      apiBases: bases,
      pollInterval: Duration(milliseconds: (((j['poll_interval_s'] ?? 2) as num) * 1000).round().clamp(1000, 30000)),
      staleAfterS: ((j['stale_after_s'] ?? 10) as num).toDouble(),
      minBuild: (j['min_build'] ?? 0) as int,
      updateUrl: j['update_url'] as String?,
      offsetS: ((j['offset_s'] ?? {}) as Map).map((k, v) => MapEntry(k as String, (v as num).toDouble())),
    );
  }
}

/// Fetch config at startup; fall back to the last good copy, then to compiled-in defaults.
class ConfigRepo {
  Future<AppConfig> load() async {
    final prefs = await SharedPreferences.getInstance();
    try {
      final r = await http.get(Uri.parse(kConfigUrl)).timeout(const Duration(seconds: 4));
      if (r.statusCode == 200) {
        final cfg = AppConfig.fromJson(jsonDecode(r.body) as Map<String, dynamic>); // validates
        await prefs.setString(_kPrefsKey, r.body);
        return cfg;
      }
    } catch (_) {/* fall through */}
    final cached = prefs.getString(_kPrefsKey);
    if (cached != null) {
      try {
        return AppConfig.fromJson(jsonDecode(cached) as Map<String, dynamic>);
      } catch (_) {}
    }
    return AppConfig.defaults;
  }
}

enum AdStatus { ad, content, unknown }

class StationState {
  final AdStatus status;
  final double? since; // epoch seconds when the server heard this status begin
  const StationState(this.status, this.since);
  static const unknown = StationState(AdStatus.unknown, null);
}

/// Polls /v2/state. Anything stale, missing or unreachable becomes `unknown`.
class AdStateClient {
  AdStateClient(this.cfg);
  final AppConfig cfg;
  int _baseIdx = 0;
  DateTime _lastOk = DateTime.fromMillisecondsSinceEpoch(0);
  DateTime _lastPrimaryProbe = DateTime.fromMillisecondsSinceEpoch(0);
  Map<String, StationState> _last = {};
  int _failures = 0;

  /// server clock minus phone clock, seconds (from /v2/state `server_time`, RTT-compensated). `since` is a SERVER
  /// timestamp, so the phone must compare it against server time, not its own (phones are often seconds off).
  double clockSkewS = 0;

  /// True while ad-skipping is live; drive the "Ad-skip paused" chip from this.
  bool get healthy => DateTime.now().difference(_lastOk).inMilliseconds < cfg.staleAfterS * 1000;

  Map<String, StationState> get current => healthy ? _last : {};

  /// Next delay to wait before calling poll() again (backs off while failing).
  Duration get nextDelay {
    if (_failures == 0) return cfg.pollInterval;
    final ms = min(30000, 2000 * pow(2, _failures - 1).toInt()) + Random().nextInt(1000);
    return Duration(milliseconds: ms);
  }

  Future<void> poll() async {
    // Try the primary again every 60 s if we failed over.
    if (_baseIdx != 0 && DateTime.now().difference(_lastPrimaryProbe).inSeconds >= 60) {
      _lastPrimaryProbe = DateTime.now();
      if (await _tryBase(0)) return;
    }
    for (var i = 0; i < cfg.apiBases.length; i++) {
      final idx = (_baseIdx + i) % cfg.apiBases.length;
      if (await _tryBase(idx)) return;
    }
    _failures++;
  }

  Future<bool> _tryBase(int idx) async {
    try {
      final sentAt = DateTime.now();
      final r = await http
          .get(Uri.parse('${cfg.apiBases[idx]}/v2/state'))
          .timeout(const Duration(seconds: 3));
      if (r.statusCode != 200) return false;
      final j = jsonDecode(r.body) as Map<String, dynamic>;
      final serverTime = (j['server_time'] as num?)?.toDouble();
      final skew = serverTime == null
          ? null
          : serverTime - (sentAt.millisecondsSinceEpoch + DateTime.now().millisecondsSinceEpoch) / 2000.0;
      final stations = (j['stations'] as Map<String, dynamic>);
      final parsed = <String, StationState>{};
      var anyFresh = false;
      stations.forEach((name, raw) {
        final m = raw as Map<String, dynamic>;
        final age = (m['audio_age_s'] as num?)?.toDouble();
        final fresh = age != null && age <= cfg.staleAfterS;
        final status = !fresh
            ? AdStatus.unknown
            : switch (m['status']) { 'ad' => AdStatus.ad, 'content' => AdStatus.content, _ => AdStatus.unknown };
        anyFresh |= status != AdStatus.unknown;
        parsed[name] = StationState(status, (m['since'] as num?)?.toDouble());
      });
      if (!anyFresh) return false; // a reachable but deaf server is not a healthy server
      _last = parsed;
      if (skew != null) clockSkewS = skew;
      _baseIdx = idx;
      _lastOk = DateTime.now();
      _failures = 0;
      return true;
    } catch (_) {
      return false;
    }
  }
}

/// Fail-safe switching rule. Returns the station id to switch to, 'spotify', or null (= stay put).
/// Leave the current station ONLY on a fresh "ad" whose start has reached the phone's speaker.
String? pickTarget({
  required String current,
  required List<String> ranked, // best first
  required Map<String, StationState> state, // from AdStateClient.current
  required Map<String, double> offsetS,
  double clockSkewS = 0, // AdStateClient.clockSkewS
}) {
  final cur = state[current] ?? StationState.unknown;
  if (cur.status != AdStatus.ad) return null; // content or unknown: never cut
  final since = cur.since;
  if (since != null) {
    final nowS = DateTime.now().millisecondsSinceEpoch / 1000.0 + clockSkewS; // in server time
    final reachesPhoneAt = since + (offsetS[current] ?? 0);
    if (nowS < reachesPhoneAt) return null; // the ad hasn't reached the listener yet: wait
  }
  for (final s in ranked) {
    if (s != current && state[s]?.status == AdStatus.content) return s;
  }
  return 'spotify';
}
