import 'dart:async';

/// Lifecycle state of an asynchronous [StatefulLocalModelRunner].
enum LocalModelStatus {
  loading,
  ready,
  unavailable,
  error,
}

/// Optional L2 local neural/LLM rewriter interface (e.g. ONNX / llama.cpp
/// running in a dedicated background Isolate).
///
/// Implementations return rewritten Hong Kong colloquial Cantonese, or `null`
/// when no rewrite is available / needed so the caller safely falls back.
abstract class LocalCantoneseModelRunner {
  const LocalCantoneseModelRunner();

  /// Attempts to rewrite Standard Written Chinese [input] into idiomatic
  /// Hong Kong colloquial Cantonese.
  ///
  /// Returns `null` to signal pass-through / fallback to the original text.
  Future<String?> rewrite(String input);
}

/// Stateful [LocalCantoneseModelRunner] exposing background loading status and
/// native/isolate cleanup lifecycle without introducing Flutter UI dependencies.
abstract class StatefulLocalModelRunner implements LocalCantoneseModelRunner {
  /// Current initialization / readiness status.
  LocalModelStatus get currentStatus;

  /// Broadcast stream of status transitions for UI or listener updates.
  Stream<LocalModelStatus> get statusStream;

  /// Optional diagnostic error message when [currentStatus] is
  /// [LocalModelStatus.error].
  String? get lastError;

  /// Releases background isolates and native runtime sessions.
  Future<void> dispose();
}

/// Default zero-model L2 runner used when no local neural model is bundled.
class NoOpModelRunner implements LocalCantoneseModelRunner {
  const NoOpModelRunner();

  @override
  Future<String?> rewrite(String input) async => null;
}
