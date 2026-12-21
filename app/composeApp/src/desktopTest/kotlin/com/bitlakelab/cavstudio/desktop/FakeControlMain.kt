package com.bitlakelab.cavstudio.desktop

import com.sun.net.httpserver.HttpServer
import java.io.File
import java.net.InetSocketAddress

/**
 * A stand-in for `cav-studio-control` run as a child process by the launcher tests: takes the
 * same `--data-dir` and `--listen` arguments, writes `admin.token`, answers `/v1/status` and an
 * authorized `/v1/nodes`, and exits on SIGTERM. `--fail` exits at once with code 3.
 */
object FakeControlMain {
    @JvmStatic
    fun main(args: Array<String>) {
        if ("--fail" in args) {
            println("error: cannot open the database")
            System.exit(3)
        }
        val dataDir = File(args[args.indexOf("--data-dir") + 1])
        val listen = args[args.indexOf("--listen") + 1]
        val port = listen.substringAfterLast(':').toInt()
        if ("--slow" in args) Thread.sleep(400)
        val token = "tok-" + ProcessHandle.current().pid()
        dataDir.mkdirs()
        File(dataDir, "admin.token").writeText(token + "\n")
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", port), 0)
        server.createContext("/v1/status") { ex ->
            val body = """{"api_version":"1","control_version":"0.1.0","started_at":1,"server_urls":["http://127.0.0.1:$port"],"nodes_online":0,"runs_active":0}"""
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, body.length.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.createContext("/v1/nodes") { ex ->
            val ok = ex.requestHeaders.getFirst("Authorization") == "Bearer $token"
            val body = if (ok) "[]" else """{"code":"unauthorized","message":"bad token"}"""
            ex.sendResponseHeaders(if (ok) 200 else 401, body.length.toLong())
            ex.responseBody.use { it.write(body.toByteArray()) }
        }
        server.start()
        println("listening on $listen")
        Runtime.getRuntime().addShutdownHook(Thread { server.stop(0) })
        Thread.currentThread().join()
    }
}
