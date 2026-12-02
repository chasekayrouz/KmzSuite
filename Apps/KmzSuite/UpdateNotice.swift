import Darwin
import Foundation
import KmzMacSupport
import Security
import SwiftUI

/// The newest public KmzSuite release, read from the release feed. Nothing in the feed can
/// supply a URL: the release page is always derived from the validated version.
struct UpdateRelease: Equatable {
    static let releases = "https://github.com/chasekayrouz/KmzSuite/releases"
    static let feedURL = URL(string: releases + "/latest/download/appcast.xml")!
    static let byteLimit = 32 * 1024
    let build: Int
    let version: String
    let minimumSystem: [Int]
    var page: URL { URL(string: Self.releases + "/tag/v" + version)! }

    enum InvalidFeed: Error { case invalid }

    static func number(_ text: String) -> Int? {
        guard (1...19).contains(text.utf8.count), text == "0" || !text.hasPrefix("0"),
              text.utf8.allSatisfy({ (48...57).contains($0) }) else { return nil }
        return Int(text)
    }

    static func components(_ text: String, minimumCount: Int = 3) -> [Int]? {
        let parts = text.components(separatedBy: ".")
        let numbers = parts.compactMap(number)
        guard (minimumCount...3).contains(parts.count), numbers.count == parts.count else { return nil }
        return numbers + Array(repeating: 0, count: 3 - numbers.count)
    }

    func isAvailable(after currentBuild: Int, on system: OperatingSystemVersion) -> Bool {
        build > currentBuild
            && ![system.majorVersion, system.minorVersion, system.patchVersion].lexicographicallyPrecedes(minimumSystem)
    }

    static func parse(_ data: Data) throws -> Self {
        // The producer writes plain UTF-8 XML. Disallow DTDs before parsing, including
        // internal entity expansion.
        guard data.count <= byteLimit, let xml = String(data: data, encoding: .utf8),
              !xml.contains("\0"), !xml.contains("<!DOCTYPE"),
              xml.range(of: #"<\?xml\s+[^?]*\bencoding\s*=\s*['"](?!utf-8['"])"#,
                        options: [.regularExpression, .caseInsensitive]) == nil else { throw InvalidFeed.invalid }
        let reader = AppcastReader()
        let parser = XMLParser(data: data)
        parser.delegate = reader
        parser.shouldProcessNamespaces = true
        parser.externalEntityResolvingPolicy = .never
        guard parser.parse(), parser.parserError == nil, reader.complete,
              let build = reader.fields["version"].flatMap(number), build > 0,
              let version = reader.fields["shortVersionString"], components(version) != nil,
              let system = reader.fields["minimumSystemVersion"].flatMap({ components($0, minimumCount: 1) }),
              reader.fields["link"] == releases + "/tag/v" + version else { throw InvalidFeed.invalid }
        return Self(build: build, version: version, minimumSystem: system)
    }
}

private final class AppcastReader: NSObject, XMLParserDelegate {
    private var depth = 0
    private var channels = 0
    private var items = 0
    private var insideItem = false
    private var field: String?
    private var buffer = ""
    var fields = [String: String]()
    var complete: Bool { depth == 0 && channels == 1 && items == 1 }

    func parser(_ parser: XMLParser, didStartElement name: String, namespaceURI ns: String?,
                qualifiedName: String?, attributes: [String: String]) {
        depth += 1
        let namespace = ns ?? ""
        switch depth {
        case 1:
            guard name == "rss", namespace.isEmpty, attributes["version"] == "2.0" else { parser.abortParsing(); return }
        case 2:
            channels += 1
            guard name == "channel", namespace.isEmpty, channels == 1 else { parser.abortParsing(); return }
        case 3 where name == "item" && namespace.isEmpty:
            items += 1
            guard items == 1 else { parser.abortParsing(); return }
            insideItem = true
        case 4 where insideItem:
            let known: Bool
            switch namespace {
            case "http://www.andymatuschak.org/xml-namespaces/sparkle":
                known = ["version", "shortVersionString", "minimumSystemVersion"].contains(name)
            default: known = namespace.isEmpty && name == "link"
            }
            if known {
                guard fields[name] == nil else { parser.abortParsing(); return }
                field = name
                buffer = ""
            }
        default:
            if depth > 12 || field != nil { parser.abortParsing() }
        }
    }

    func parser(_ parser: XMLParser, foundCharacters text: String) {
        if field != nil { buffer += text }
    }

    func parser(_ parser: XMLParser, foundCDATA data: Data) {
        if field != nil { buffer += String(decoding: data, as: UTF8.self) }
    }

    func parser(_ parser: XMLParser, didEndElement name: String, namespaceURI: String?, qualifiedName: String?) {
        if depth == 4, let field {
            fields[field] = buffer.trimmingCharacters(in: .whitespacesAndNewlines)
            self.field = nil
        }
        if depth == 3 { insideItem = false }
        depth -= 1
    }
}

protocol UpdateFetching: Sendable {
    func fetch() async throws -> Data
}

/// Fetches the feed with no cookies, credentials, cache or version details. The request
/// names only the app; GitHub necessarily sees the network address, as for any web request.
struct AppcastFetcher: UpdateFetching {
    static let userAgent = "KmzSuite"
    var url = UpdateRelease.feedURL

    fileprivate static func request(_ url: URL) -> URLRequest {
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 10)
        request.httpShouldHandleCookies = false
        request.allHTTPHeaderFields = ["User-Agent": userAgent, "Accept": "application/xml",
                                       "Accept-Language": "*", "Accept-Encoding": "identity"]
        return request
    }

    func fetch() async throws -> Data {
        let config = URLSessionConfiguration.ephemeral
        config.httpCookieStorage = nil
        config.httpShouldSetCookies = false
        config.urlCredentialStorage = nil
        config.urlCache = nil
        config.timeoutIntervalForResource = 10
        let session = URLSession(configuration: config, delegate: AppcastRedirects(), delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        let (bytes, response) = try await session.bytes(for: Self.request(url))
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else { throw URLError(.badServerResponse) }
        guard response.expectedContentLength <= UpdateRelease.byteLimit else { throw UpdateRelease.InvalidFeed.invalid }
        var data = Data()
        for try await byte in bytes {
            guard data.count < UpdateRelease.byteLimit else { throw UpdateRelease.InvalidFeed.invalid }
            data.append(byte)
        }
        return data
    }
}

private final class AppcastRedirects: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        guard let url = request.url, url.scheme == "https", url.user == nil, url.password == nil,
              url.port == nil || url.port == 443,
              ["github.com", "release-assets.githubusercontent.com"].contains(url.host?.lowercased()) else {
            completionHandler(nil)
            return
        }
        completionHandler(AppcastFetcher.request(url))
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        completionHandler(challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust
                          ? .performDefaultHandling : .cancelAuthenticationChallenge, nil)
    }
}

/// Automatic checks belong only to the notarized launcher: its exact bundle identifier, signed
/// by the suite's Developer ID Application team, and not running a smoke test. Source builds and
/// `--test-signing` rehearsals are ad hoc signed and fail the signature requirement.
enum UpdateEligibility {
    static let bundleIdentifier = "org.kmzsuite.launcher"
    static let team = "W2JKN2XJC7"
    static let requirement = #"identifier "org.kmzsuite.launcher" and anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists and certificate leaf[field.1.2.840.113635.100.6.1.13] exists and certificate leaf[subject.OU] = "W2JKN2XJC7""#

    static func allows(bundleID: String?, arguments: [String],
                       verifySignature: () -> Bool = signedByReleaseTeam) -> Bool {
        bundleID == bundleIdentifier && !arguments.contains(where: { $0.hasPrefix("--smoke") }) && verifySignature()
    }

    private static func signedByReleaseTeam() -> Bool {
        var code: SecCode?, requirement: SecRequirement?
        let flags = SecCSFlags()
        guard SecCodeCopySelf(flags, &code) == errSecSuccess, let code,
              SecRequirementCreateWithString(Self.requirement as CFString, flags, &requirement) == errSecSuccess,
              let requirement else { return false }
        return SecCodeCheckValidity(code, .noNetworkAccess, requirement) == errSecSuccess
    }
}

@MainActor final class UpdateNotice: ObservableObject {
    enum Result: Equatable { case available(UpdateRelease), current, failed, malformed }
    enum Key {
        static let enabled = "updates.automatic", attempt = "updates.lastAttempt"
        static let skipped = "updates.skippedBuild", acknowledged = "updates.introductionAcknowledged"
    }
    static let interval: TimeInterval = 24 * 60 * 60
    let eligible: Bool
    let version: String
    let currentBuild: Int?
    private let attemptLock: URL?
    private let defaults: UserDefaults?
    private let fetcher: any UpdateFetching
    private let now: () -> Date
    private let system: OperatingSystemVersion
    private let sleep: @MainActor (TimeInterval) async throws -> Void
    private var timer: Task<Void, Never>?
    private var launcherReady = false
    private var manualResultRequested = false
    private var activeCheck: Task<Data, Error>?
    @Published var result: Result?
    @Published private(set) var introduction: Bool
    var isShowingNotice: Bool { introduction || result != nil }
    @Published var automatic: Bool {
        didSet {
            guard eligible || !automatic else { automatic = false; return }
            defaults?.set(automatic, forKey: Key.enabled)
            introduction = eligible && automatic && defaults?.bool(forKey: Key.acknowledged) != true
            if !automatic && !manualResultRequested {
                activeCheck?.cancel()
                activeCheck = nil
            }
            schedule()
        }
    }

    static func live() -> UpdateNotice {
        let bundle = Bundle.main
        let eligible = UpdateEligibility.allows(bundleID: bundle.bundleIdentifier, arguments: CommandLine.arguments)
        let info = bundle.infoDictionary ?? [:]
        return UpdateNotice(eligible: eligible, version: info["CFBundleShortVersionString"] as? String ?? "",
                            build: info["CFBundleVersion"] as? String, defaults: .standard,
                            attemptLock: eligible ? URL.applicationSupportDirectory
                                .appending(path: "KmzSuite/update-check.lock") : nil)
    }

    init(eligible: Bool, version: String, build: String?, defaults: UserDefaults, attemptLock: URL? = nil,
         fetcher: any UpdateFetching = AppcastFetcher(), now: @escaping () -> Date = Date.init,
         system: OperatingSystemVersion = ProcessInfo.processInfo.operatingSystemVersion,
         sleep: @escaping @MainActor (TimeInterval) async throws -> Void = { try await Task.sleep(for: .seconds($0)) }) {
        self.eligible = eligible
        self.version = version
        currentBuild = build.flatMap(UpdateRelease.number)
        self.attemptLock = attemptLock
        // Ineligible copies (source builds, test signing, smoke runs) can share the launcher's
        // identifier. Their notices are transient and never read or change the check history.
        self.defaults = eligible ? defaults : nil
        self.fetcher = fetcher
        self.now = now
        self.system = system
        self.sleep = sleep
        let enabled = eligible && (defaults.object(forKey: Key.enabled) as? Bool ?? true)
        automatic = enabled
        introduction = enabled && !defaults.bool(forKey: Key.acknowledged)
    }

    deinit { timer?.cancel(); activeCheck?.cancel() }

    func launcherAppeared() {
        guard !launcherReady else { return }
        launcherReady = true
        schedule()
    }

    func acknowledgeIntroduction() {
        guard introduction else { return }
        defaults?.set(true, forKey: Key.acknowledged)
        introduction = false
        schedule()
    }

    private var automaticAllowed: Bool { launcherReady && eligible && automatic && !introduction }
    private var timeRemaining: TimeInterval {
        guard let attempt = defaults?.object(forKey: Key.attempt) as? Date else { return 0 }
        let current = now()
        if attempt > current {
            defaults?.set(current, forKey: Key.attempt)
            return Self.interval
        }
        return max(0, attempt.addingTimeInterval(Self.interval).timeIntervalSince(current))
    }

    private func schedule() {
        timer?.cancel()
        guard automaticAllowed else { return }
        timer = Task { [weak self, sleep] in
            var delay: TimeInterval = 10
            while !Task.isCancelled {
                do { try await sleep(delay) } catch { return }
                guard !Task.isCancelled, let self else { return }
                await self.check(manual: false)
                delay = max(10, min(Self.interval, self.timeRemaining))
            }
        }
    }

    // Two launcher processes can share preferences (for example, via open -n).
    private func claimAttempt(manual: Bool) -> Bool {
        guard let defaults else { return manual }
        var descriptor: Int32 = -1
        defer { if descriptor >= 0 { close(descriptor) } }
        if let attemptLock {
            do {
                try FileManager.default.createDirectory(at: attemptLock.deletingLastPathComponent(),
                                                        withIntermediateDirectories: true)
            } catch { return manual }
            descriptor = open(attemptLock.path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard descriptor >= 0, flock(descriptor, LOCK_EX | LOCK_NB) == 0 else { return manual }
            guard defaults.synchronize() else { return manual }
        }
        if !manual && (defaults.object(forKey: Key.enabled) as? Bool == false
                        || !defaults.bool(forKey: Key.acknowledged) || timeRemaining > 0) { return false }
        defaults.set(now(), forKey: Key.attempt)
        return attemptLock == nil || defaults.synchronize() || manual
    }

    func check(manual: Bool) async {
        guard !introduction, manual || (automaticAllowed && timeRemaining == 0) else { return }
        if activeCheck != nil {
            if manual { manualResultRequested = true }
            return
        }
        guard let currentBuild, currentBuild > 0 else {
            if manual { result = .failed }
            return
        }
        guard claimAttempt(manual: manual) else { return }
        let task = Task { [fetcher] in
            try Task.checkCancellation()
            return try await fetcher.fetch()
        }
        activeCheck = task
        manualResultRequested = manual
        defer {
            if activeCheck == task { activeCheck = nil; manualResultRequested = false }
        }
        do {
            let data = try await task.value
            guard activeCheck == task else { return }
            let release = try UpdateRelease.parse(data)
            if release.isAvailable(after: currentBuild, on: system) {
                let skipped = defaults?.integer(forKey: Key.skipped) == release.build
                result = manualResultRequested || !skipped ? .available(release) : nil
            } else { result = manualResultRequested ? .current : nil }
        } catch {
            if activeCheck == task && manualResultRequested { result = error is UpdateRelease.InvalidFeed ? .malformed : .failed }
        }
    }

    func skip(_ release: UpdateRelease) {
        defaults?.set(release.build, forKey: Key.skipped)
        result = nil
    }
}

struct UpdateCommands: Commands {
    @ObservedObject var updates: UpdateNotice

    var body: some Commands {
        CommandGroup(after: .appInfo) {
            Button("Check for Updates…") { Task { await updates.check(manual: true) } }
                .disabled(updates.introduction)
            if updates.eligible {
                Toggle("Check for Updates Automatically", isOn: $updates.automatic)
            }
        }
    }
}

struct UpdateBanner: View {
    @EnvironmentObject private var updates: UpdateNotice
    @Environment(\.openURL) private var openURL

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            switch updates.result {
            case .available(let release):
                Text("KmzSuite \(release.version) (build \(release.build)) is available.").font(.headline)
                Text("You have \(updates.version). Download opens the release page in your browser.")
                    .font(.caption).foregroundStyle(SuiteTheme.muted)
                HStack {
                    Button("Download…") { openURL(release.page); updates.result = nil }
                    Button("Skip This Build") { updates.skip(release) }
                    Button("Later") { updates.result = nil }
                }
            case .none:
                Text("The launcher can check GitHub for a new build once a day. GitHub receives the app name and your IP address. You can turn checks off in the KmzSuite menu.")
                    .fixedSize(horizontal: false, vertical: true)
                HStack {
                    Spacer()
                    Button("Turn Off") { updates.acknowledgeIntroduction(); updates.automatic = false }
                    Button("OK") { updates.acknowledgeIntroduction() }.keyboardShortcut(.defaultAction)
                }
            case .some(let status):
                HStack {
                    switch status {
                    case .malformed: Text("KmzSuite couldn’t check for updates because the release feed is malformed.")
                    case .failed: Text("KmzSuite couldn’t check for updates.")
                    default: Text("There’s no newer version of KmzSuite available for this Mac.")
                    }
                    Spacer()
                    Button("OK") { updates.result = nil }
                }
            }
        }
        .padding(12).frame(maxWidth: .infinity, alignment: .leading)
        .background(SuiteTheme.paper, in: RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(SuiteTheme.border, lineWidth: 1))
    }
}
