import Darwin
import Foundation
import Testing
@testable import KmzSuite

private let releases = "https://github.com/chasekayrouz/KmzSuite/releases"
private let writerSample = #"""
<?xml version='1.0' encoding='utf-8'?>
<rss version="2.0" xmlns:sparkle="http://www.andymatuschak.org/xml-namespaces/sparkle"><channel><title>KmzSuite</title><link>https://github.com/chasekayrouz/KmzSuite/releases</link><description>KmzSuite releases</description><item><title>KmzSuite 0.15.0</title><link>https://github.com/chasekayrouz/KmzSuite/releases/tag/v0.15.0</link><sparkle:version>15</sparkle:version><sparkle:shortVersionString>0.15.0</sparkle:shortVersionString><sparkle:minimumSystemVersion>15.0.0</sparkle:minimumSystemVersion></item></channel></rss>
"""#

private func item(_ version: String = "0.15.0", build: String = "15", system: String = "15.2.1") -> String {
    """
    <item><s:version>\(build)</s:version><s:shortVersionString>\(version)</s:shortVersionString>
    <s:minimumSystemVersion>\(system)</s:minimumSystemVersion>
    <link>\(releases)/tag/v\(version)</link></item>
    """
}
private func feed(_ items: String = item()) -> Data {
    Data("""
    <rss version="2.0" xmlns:s="http://www.andymatuschak.org/xml-namespaces/sparkle">
    <channel><title>KmzSuite</title>\(items)</channel></rss>
    """.utf8)
}

private actor FeedStub: UpdateFetching {
    var response: Data?
    private(set) var count = 0
    init(_ response: Data?) { self.response = response }
    func set(_ data: Data?) { response = data }
    func fetch() throws -> Data {
        count += 1
        guard let response else { throw URLError(.notConnectedToInternet) }
        return response
    }
}

@MainActor private final class UpdateDelay {
    let waiting = AsyncStream<Void>.makeStream()
    let ticks = AsyncStream<Void>.makeStream()
    let cancelled = AsyncStream<Void>.makeStream()
    private(set) var intervals: [TimeInterval] = []

    func sleep(_ seconds: TimeInterval) async throws {
        intervals.append(seconds)
        waiting.continuation.yield(())
        var iterator = ticks.stream.makeAsyncIterator()
        _ = await iterator.next()
        if Task.isCancelled {
            cancelled.continuation.yield(())
            throw CancellationError()
        }
    }
}

private actor HeldFeed: UpdateFetching {
    let started = AsyncStream<Void>.makeStream()
    private var hold: CheckedContinuation<Void, Never>?
    private(set) var wasCancelled = false

    func fetch() async -> Data {
        await withCheckedContinuation {
            hold = $0
            started.continuation.yield(())
        }
        wasCancelled = Task.isCancelled
        return feed() // Deliver late bytes even if the caller already cancelled.
    }

    func finish() { hold?.resume(); hold = nil }
}

private struct EventDeadlinePassed: Error { let what: String }

private func nextEvent(of stream: AsyncStream<Void>, within seconds: Double = 10, _ what: String) async throws {
    let arrived = await withTaskGroup(of: Bool.self) { group in
        group.addTask { for await _ in stream { return true }; return false }
        group.addTask { try? await Task.sleep(for: .seconds(seconds)); return false }
        let first = await group.next() ?? false
        group.cancelAll()
        return first
    }
    if !arrived { throw EventDeadlinePassed(what: what) }
}

@MainActor private func withDefaults(_ body: @MainActor (UserDefaults) async throws -> Void) async throws {
    let suite = "KmzSuiteUpdateNoticeTests." + UUID().uuidString
    let defaults = try #require(UserDefaults(suiteName: suite))
    defer { defaults.removePersistentDomain(forName: suite) }
    try await body(defaults)
}

private let system15 = OperatingSystemVersion(majorVersion: 15, minorVersion: 3, patchVersion: 0)

@Suite struct UpdateNoticeTests {
    @Test func parsesReleaseWriterSample() throws {
        let release = try UpdateRelease.parse(Data((writerSample + "\n").utf8))
        #expect(release == UpdateRelease(build: 15, version: "0.15.0", minimumSystem: [15, 0, 0]))
        #expect(release.page.absoluteString == releases + "/tag/v0.15.0")
        #expect(UpdateRelease.feedURL.absoluteString == releases + "/latest/download/appcast.xml")
    }

    @Test func versionOrderingAndMinimumSystem() throws {
        let release = try UpdateRelease.parse(feed())
        for (patch, expected) in [(0, false), (1, true), (2, true)] {
            let system = OperatingSystemVersion(majorVersion: 15, minorVersion: 2, patchVersion: patch)
            #expect(release.isAvailable(after: 14, on: system) == expected)
            #expect(!release.isAvailable(after: 15, on: system))
            #expect(!release.isAvailable(after: 16, on: system))
        }
        let rebuilt = try UpdateRelease.parse(feed(item("0.15.0", build: "16")))
        #expect(rebuilt.isAvailable(after: release.build, on: system15))
    }

    @Test func malformedAndOversized() {
        let good = item()
        let badItems = ["", good + good,
                        good.replacingOccurrences(of: "<s:version>15</s:version>", with: ""),
                        good.replacingOccurrences(of: "<s:shortVersionString>0.15.0</s:shortVersionString>", with: ""),
                        good.replacingOccurrences(of: "<s:minimumSystemVersion>15.2.1</s:minimumSystemVersion>", with: ""),
                        good.replacingOccurrences(of: "<link>\(releases)/tag/v0.15.0</link>", with: ""),
                        item(build: "-1"), item(build: "0"), item(build: "015"), item(build: "1.5"),
                        item(build: String(repeating: "9", count: 40)),
                        item("0.15"), item("v0.15.0"), item("0.15.0-beta"), item("0.15.0.1"),
                        item(String(repeating: "0", count: 500) + ".8.0"),
                        item(system: "15..1"),
                        good.replacingOccurrences(of: "tag/v0.15.0", with: "tag/v1.0.0"),
                        good.replacingOccurrences(of: "https://github.com/", with: "https://example.org/"),
                        good.replacingOccurrences(of: "chasekayrouz/KmzSuite", with: "chasekayrouz/SeqDeck"),
                        good.replacingOccurrences(of: "</item>", with: "<s:version>16</s:version></item>"),
                        good.replacingOccurrences(of: ">15<", with: "><child>15</child><")]
        let badXML = [Data(), Data("<rss>".utf8), Data("not xml".utf8),
                      Data("<?xml version='1.0' encoding='UTF-7'?>".utf8) + feed(), feed() + Data("<extra/>".utf8),
                      Data("<!DOCTYPE rss [<!ENTITY test 'thing'>]>".utf8) + feed(),
                      Data(String(decoding: feed(), as: UTF8.self).replacingOccurrences(of: "version=\"2.0\"", with: "version=\"0.9\"").utf8),
                      Data(repeating: 32, count: UpdateRelease.byteLimit + 1),
                      feed(String(repeating: "<deep>", count: 13) + String(repeating: "</deep>", count: 13) + good)]
        for data in badItems.map(feed) + badXML {
            #expect(throws: UpdateRelease.InvalidFeed.self) { try UpdateRelease.parse(data) }
        }
    }

    @Test func olderMinimumVersionSpellings() throws {
        for (text, expected) in [("15", [15, 0, 0]), ("15.2", [15, 2, 0])] {
            let parsed = try UpdateRelease.parse(feed(item(system: text)))
            #expect(parsed.minimumSystem == expected)
        }
    }

    @Test func eligibility() {
        let launcher = UpdateEligibility.bundleIdentifier
        #expect(launcher == "org.kmzsuite.launcher")
        let ids: [String?] = [launcher, "org.kmzsuite.viewer", "org.kmzsuite.convert", launcher + ".development", nil]
        let argumentSets = [["KmzSuite"], ["KmzSuite", "--smoke-output", "/x"], ["KmzSuite", "--smoke-launch-all"]]
        for id in ids {
            for arguments in argumentSets {
                for releaseSignature in [false, true] {
                    #expect(UpdateEligibility.allows(bundleID: id, arguments: arguments, verifySignature: { releaseSignature }) ==
                            (id == launcher && arguments == ["KmzSuite"] && releaseSignature))
                }
            }
        }
        #expect(UpdateEligibility.requirement.contains(#"identifier "org.kmzsuite.launcher""#))
        #expect(UpdateEligibility.requirement.contains(#"certificate leaf[subject.OU] = "W2JKN2XJC7""#))
    }

    @Test func realSignatureCheckRejectsUnsignedTestRunner() {
        #expect(!UpdateEligibility.allows(bundleID: UpdateEligibility.bundleIdentifier, arguments: []))
    }

    @MainActor @Test func firstScheduledRequestFollowsAcknowledgment() async throws {
        try await withDefaults { defaults in
            let stub = FeedStub(feed())
            let delay = UpdateDelay()
            let updates = UpdateNotice(eligible: true, version: "0.14.0", build: "14", defaults: defaults, fetcher: stub,
                                       now: { Date(timeIntervalSince1970: 1_000_000) }, system: system15, sleep: delay.sleep)
            defer { updates.automatic = false }
            #expect(updates.automatic && updates.introduction)
            updates.launcherAppeared()
            await updates.check(manual: false)
            #expect(updates.introduction && delay.intervals.isEmpty)
            #expect(await stub.count == 0)
            updates.acknowledgeIntroduction()
            try await nextEvent(of: delay.waiting.stream, "initial update delay")
            #expect(delay.intervals == [10])
            #expect(await stub.count == 0)
            delay.ticks.continuation.yield(())
            try await nextEvent(of: delay.waiting.stream, "daily update delay")
            #expect(delay.intervals == [10, UpdateNotice.interval])
            #expect(await stub.count == 1)
            let release = try UpdateRelease.parse(feed())
            #expect(updates.result == .available(release))
        }
    }

    @MainActor @Test func optOutPersistsAndStopsAutomaticChecks() async throws {
        try await withDefaults { defaults in
            let stub = FeedStub(feed())
            let updates = UpdateNotice(eligible: true, version: "0.14.0", build: "14", defaults: defaults, fetcher: stub, system: system15)
            updates.launcherAppeared()
            updates.acknowledgeIntroduction()
            updates.automatic = false
            await updates.check(manual: false)
            #expect(await stub.count == 0)
            let reopened = UpdateNotice(eligible: true, version: "0.14.0", build: "14", defaults: defaults, fetcher: stub, system: system15)
            reopened.launcherAppeared()
            #expect(!reopened.automatic && !reopened.introduction)
            await reopened.check(manual: false)
            #expect(await stub.count == 0)
            await reopened.check(manual: true)
            let release = try UpdateRelease.parse(feed())
            #expect(await stub.count == 1)
            #expect(reopened.result == .available(release))
            // Turning it back on after acknowledgment does not repeat the note.
            reopened.automatic = true
            #expect(!reopened.introduction)
        }
    }

    @MainActor @Test func requestsWaitForFirstRunAcknowledgment() async throws {
        try await withDefaults { defaults in
            let stub = FeedStub(feed())
            @MainActor func open() -> UpdateNotice {
                UpdateNotice(eligible: true, version: "0.14.0", build: "14", defaults: defaults, fetcher: stub, system: system15)
            }
            var updates = open()
            updates.launcherAppeared()
            updates = open()
            updates.launcherAppeared()
            await updates.check(manual: false)
            #expect(await stub.count == 0)
            await updates.check(manual: true)
            #expect(await stub.count == 0)
            #expect(updates.introduction && updates.result == nil)
            updates.acknowledgeIntroduction()
            await updates.check(manual: true)
            #expect(await stub.count == 1)
            let release = try UpdateRelease.parse(feed())
            #expect(!updates.introduction && updates.result == .available(release))
            #expect(!open().introduction)
        }
    }

    @MainActor @Test func disablingCancelsPendingTimer() async throws {
        try await withDefaults { defaults in
            let delay = UpdateDelay()
            let stub = FeedStub(feed())
            let updates = UpdateNotice(eligible: true, version: "0.14.0", build: "14", defaults: defaults, fetcher: stub, sleep: delay.sleep)
            updates.launcherAppeared()
            updates.acknowledgeIntroduction()
            try await nextEvent(of: delay.waiting.stream, "pending automatic check")
            updates.automatic = false
            try await nextEvent(of: delay.cancelled.stream, "cancelled automatic check")
            #expect(await stub.count == 0)
        }
    }

    @MainActor @Test func disablingDiscardsEvenALateReplyAfterReenabling() async throws {
        try await withDefaults { defaults in
            let held = HeldFeed()
            let updates = UpdateNotice(eligible: true, version: "0.14.0", build: "14", defaults: defaults, fetcher: held,
                                       system: system15, sleep: { _ in throw CancellationError() })
            updates.launcherAppeared()
            updates.acknowledgeIntroduction()
            let check = Task { await updates.check(manual: false) }
            try await nextEvent(of: held.started.stream, "automatic fetch")
            updates.automatic = false
            updates.automatic = true
            await held.finish()
            await check.value
            #expect(await held.wasCancelled)
            #expect(updates.result == nil)
        }
    }

    @MainActor @Test func oneAutomaticAttemptPerRollingDayAcrossRelaunches() async throws {
        try await withDefaults { defaults in
            let stub = FeedStub(nil)
            var date = Date(timeIntervalSince1970: 1_000_000)
            @MainActor func open() -> UpdateNotice {
                let updates = UpdateNotice(eligible: true, version: "0.14.0", build: "14", defaults: defaults, fetcher: stub,
                                           now: { date }, system: system15, sleep: { _ in throw CancellationError() })
                updates.launcherAppeared()
                return updates
            }
            var updates = open()
            updates.acknowledgeIntroduction()
            await updates.check(manual: false)
            await updates.check(manual: false)
            #expect(await stub.count == 1)
            for _ in 0..<3 {   // Relaunching cannot claim another attempt early, even after a failure.
                updates = open()
                date.addTimeInterval(UpdateNotice.interval / 4)
                await updates.check(manual: false)
            }
            #expect(await stub.count == 1)
            date.addTimeInterval(UpdateNotice.interval / 4 - 1)
            await open().check(manual: false)
            #expect(await stub.count == 1)
            date.addTimeInterval(1)
            await open().check(manual: false)
            #expect(await stub.count == 2)
            // Manual checks are always allowed and also count as the day's attempt.
            await open().check(manual: true)
            #expect(await stub.count == 3)
            date.addTimeInterval(UpdateNotice.interval - 1)
            await open().check(manual: false)
            #expect(await stub.count == 3)
        }
    }

    @MainActor @Test func futureAttemptIsRebasedOnceToCurrentTime() async throws {
        try await withDefaults { defaults in
            let stub = FeedStub(feed())
            var date = Date(timeIntervalSince1970: 1_000_000)
            defaults.set(date.addingTimeInterval(90 * UpdateNotice.interval), forKey: UpdateNotice.Key.attempt)
            @MainActor func open() -> UpdateNotice {
                let updates = UpdateNotice(eligible: true, version: "0.14.0", build: "14", defaults: defaults, fetcher: stub, now: { date })
                updates.launcherAppeared()
                return updates
            }
            var updates = open()
            updates.acknowledgeIntroduction()
            await updates.check(manual: false)
            #expect(defaults.object(forKey: UpdateNotice.Key.attempt) as? Date == date)
            updates = open()
            date.addTimeInterval(UpdateNotice.interval - 1)
            await updates.check(manual: false)
            #expect(await stub.count == 0)
            date.addTimeInterval(1)
            await updates.check(manual: false)
            #expect(await stub.count == 1)
        }
    }

    @MainActor @Test func ineligibleCopyIsManualOnlyAndTransient() async throws {
        try await withDefaults { defaults in
            let stub = FeedStub(feed())
            let copy = UpdateNotice(eligible: false, version: "0.14.0", build: "14", defaults: defaults, fetcher: stub, system: system15)
            #expect(!copy.automatic && !copy.introduction)
            copy.launcherAppeared()
            copy.automatic = true
            #expect(!copy.automatic)
            await copy.check(manual: false)
            #expect(await stub.count == 0)
            await copy.check(manual: true)
            let release = try UpdateRelease.parse(feed())
            #expect(copy.result == .available(release))
            copy.skip(release)
            #expect(defaults.dictionaryRepresentation().keys.allSatisfy { !$0.hasPrefix("updates.") })

            let installed = UpdateNotice(eligible: true, version: "0.14.0", build: "14", defaults: defaults, fetcher: stub, system: system15)
            #expect(installed.introduction)
            installed.launcherAppeared()
            installed.acknowledgeIntroduction()
            await installed.check(manual: false)
            #expect(installed.result == .available(release))
        }
    }

    @MainActor @Test func skipStaleAndCurrentResults() async throws {
        try await withDefaults { defaults in
            let stub = FeedStub(feed())
            var date = Date(timeIntervalSince1970: 1_000_000)
            @MainActor func open(_ version: String = "0.14.0", build: String = "14") -> UpdateNotice {
                let updates = UpdateNotice(eligible: true, version: version, build: build, defaults: defaults, fetcher: stub,
                                           now: { date }, system: system15, sleep: { _ in throw CancellationError() })
                updates.launcherAppeared()
                return updates
            }
            var updates = open()
            updates.acknowledgeIntroduction()
            await updates.check(manual: false)
            let release = try UpdateRelease.parse(feed())
            #expect(updates.result == .available(release))
            updates.skip(release)
            #expect(updates.result == nil)
            // A skipped version stays quiet automatically but a manual check still reports it.
            date.addTimeInterval(UpdateNotice.interval)
            updates = open()
            await updates.check(manual: false)
            #expect(updates.result == nil)
            await updates.check(manual: true)
            #expect(updates.result == .available(release))
            // A newer release than the skipped one is announced again.
            await stub.set(feed(item("0.15.0", build: "16")))
            date.addTimeInterval(UpdateNotice.interval)
            updates = open()
            await updates.check(manual: false)
            let newer = try UpdateRelease.parse(feed(item("0.15.0", build: "16")))
            #expect(updates.result == .available(newer))
            // A later quiet check that finds nothing newer clears a stale notice.
            await stub.set(feed(item("0.14.0", build: "14")))
            date.addTimeInterval(UpdateNotice.interval)
            await updates.check(manual: false)
            #expect(updates.result == nil)
            // After installing the release, the same feed is current; manual check says so.
            await stub.set(feed())
            date.addTimeInterval(UpdateNotice.interval)
            updates = open("0.15.0", build: "15")
            await updates.check(manual: false)
            #expect(updates.result == nil)
            await updates.check(manual: true)
            #expect(updates.result == .current)
            // Releases needing a newer macOS are not offered to this Mac.
            await stub.set(feed(item("0.16.0", build: "16", system: "16.0")))
            await updates.check(manual: true)
            #expect(updates.result == .current)
        }
    }

    @MainActor @Test func failuresAreQuietUnlessRequested() async throws {
        try await withDefaults { defaults in
            let failing = FeedStub(nil)
            let updates = UpdateNotice(eligible: true, version: "0.14.0", build: "14", defaults: defaults, fetcher: failing,
                                       sleep: { _ in throw CancellationError() })
            updates.launcherAppeared()
            updates.acknowledgeIntroduction()
            await updates.check(manual: false)
            #expect(await failing.count == 1 && updates.result == nil)
            await updates.check(manual: true)
            #expect(updates.result == .failed)

            for (data, expected) in [(Data(), UpdateNotice.Result.malformed), (Data("<html/>".utf8), .malformed)] {
                let stub = FeedStub(data)
                let quiet = UpdateNotice(eligible: false, version: "0.14.0", build: "14", defaults: defaults, fetcher: stub)
                await quiet.check(manual: true)
                #expect(quiet.result == expected)
            }
            let malformedQuiet = UpdateNotice(eligible: true, version: "0.14.0", build: "14", defaults: defaults, fetcher: FeedStub(Data()),
                                              now: { Date.distantFuture }, sleep: { _ in throw CancellationError() })
            malformedQuiet.launcherAppeared()
            await malformedQuiet.check(manual: false)
            #expect(malformedQuiet.result == nil)

            // An unparseable local version cannot be compared; nothing is fetched.
            let stub = FeedStub(feed())
            let unknown = UpdateNotice(eligible: false, version: "", build: nil, defaults: defaults, fetcher: stub)
            await unknown.check(manual: true)
            #expect(unknown.result == .failed)
            #expect(await stub.count == 0)
        }
    }

    @Test func refusedRedirectDoesNotFetchAnotherURL() async throws {
        let server = try LoopbackServer()
        let url = try #require(URL(string: "http://127.0.0.1:\(server.port)/appcast.xml"))
        let response = "HTTP/1.1 302 Found\r\nLocation: \(url.absoluteString)\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        let capture = Task.detached { try server.serve(response: Data(response.utf8)) }
        do {
            _ = try await AppcastFetcher(url: url).fetch()
            Issue.record("Expected the redirect to be refused")
        } catch let error as URLError {
            #expect(error.code == .badServerResponse)
        }
        _ = try await capture.value
    }

    @Test func nonSuccessStatusFails() async throws {
        let server = try LoopbackServer()
        let url = try #require(URL(string: "http://127.0.0.1:\(server.port)/appcast.xml"))
        let response = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        let capture = Task.detached { try server.serve(response: Data(response.utf8)) }
        await #expect(throws: URLError.self) { _ = try await AppcastFetcher(url: url).fetch() }
        _ = try await capture.value
    }

    @Test func loopbackRequestIsMinimal() async throws {
        let server = try LoopbackServer()
        let url = try #require(URL(string: "http://127.0.0.1:\(server.port)/appcast.xml"))
        let capture = Task.detached { try server.serve() }
        let data = try await AppcastFetcher(url: url).fetch()
        #expect(data == feed())
        let raw = try await capture.value
        let lines = raw.components(separatedBy: "\r\n")
        #expect(lines.first == "GET /appcast.xml HTTP/1.1")
        let headers = lines.dropFirst().filter { !$0.isEmpty }.map { $0.lowercased() }.sorted()
        let expected = ["Host: 127.0.0.1:\(server.port)", "User-Agent: KmzSuite", "Accept: application/xml",
                        "Accept-Language: *", "Accept-Encoding: identity", "Connection: keep-alive"]
        #expect(headers == expected.map { $0.lowercased() }.sorted())
    }
}

/// Accept exactly one connection on the IPv4 loopback interface. Bound both accept and reads.
private final class LoopbackServer: @unchecked Sendable {
    let fd: Int32
    let port: UInt16

    init() throws {
        let socketFD = socket(AF_INET, SOCK_STREAM, 0)
        guard socketFD >= 0 else { throw POSIXError(.EIO) }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        var size = socklen_t(address.sin_len)
        let ready = withUnsafeMutablePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(socketFD, $0, size) == 0 && listen(socketFD, 1) == 0 && getsockname(socketFD, $0, &size) == 0
            }
        }
        guard ready else { close(socketFD); throw POSIXError(.EADDRNOTAVAIL) }
        fd = socketFD
        port = UInt16(bigEndian: address.sin_port)
    }

    deinit { close(fd) }

    func serve(response: Data? = nil) throws -> String {
        var event = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
        guard poll(&event, 1, 10000) == 1 else { throw POSIXError(.ETIMEDOUT) }
        let client = accept(fd, nil, nil)
        guard client >= 0 else { throw POSIXError(.ECONNABORTED) }
        let socket = FileHandle(fileDescriptor: client, closeOnDealloc: true)
        var timeout = timeval(tv_sec: 10, tv_usec: 0)
        guard setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout.size(ofValue: timeout))) == 0
        else { throw POSIXError(.EIO) }
        var request = Data()
        while request.range(of: Data("\r\n\r\n".utf8)) == nil {
            guard request.count < 8192, let chunk = try socket.read(upToCount: 1), !chunk.isEmpty else { throw POSIXError(.EIO) }
            request.append(chunk)
        }
        let body = feed()
        let success = Data("HTTP/1.1 200 OK\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n".utf8) + body
        try socket.write(contentsOf: response ?? success)
        return String(decoding: request, as: UTF8.self)
    }
}
