/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.adk.kt.plugins.agentanalytics

import com.google.adk.kt.agents.CallbackContext
import com.google.adk.kt.agents.InvocationContext
import com.google.adk.kt.models.LlmRequest
import com.google.adk.kt.sessions.Session
import com.google.adk.kt.sessions.SessionKey
import com.google.adk.kt.testing.DummyAgent
import com.google.adk.kt.types.Blob
import com.google.adk.kt.types.Content
import com.google.adk.kt.types.Part
import com.google.cloud.bigquery.BigQuery
import com.google.cloud.bigquery.BigQueryOptions
import com.google.cloud.bigquery.Table
import com.google.cloud.bigquery.TableId
import java.io.IOException
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import kotlin.time.TimeSource
import kotlin.time.measureTime
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.mockito.kotlin.any
import org.mockito.kotlin.doReturn
import org.mockito.kotlin.mock
import org.mockito.kotlin.stub
import org.mockito.kotlin.whenever

class BigQueryGcsOffloadPerformanceTest {

  private class InMemoryRowWriter : RowWriter {
    val rows = CopyOnWriteArrayList<Map<String, Any?>>()

    override suspend fun write(rows: List<Map<String, Any?>>): WriteResult {
      this.rows.addAll(rows)
      return WriteResult.Written
    }

    override fun release() {}

    override fun close() {}
  }

  private fun mockBigQuery(): BigQuery {
    val bq = mock<BigQuery>()
    val table = mock<Table>()
    val options = mock<BigQueryOptions> { on { credentials } doReturn null }
    bq.stub { on { this.options } doReturn options }
    whenever(bq.getTable(any<TableId>())).thenReturn(table)
    return bq
  }

  private fun invocationContext(invocationId: String = "inv-1"): InvocationContext =
    InvocationContext(
      agent = DummyAgent("test_agent"),
      session = Session(key = SessionKey(appName = "app", userId = "user", id = "session-1")),
      invocationId = invocationId,
    )

  private fun imageContent(id: Int): Content =
    Content(
      role = "user",
      parts =
        listOf(
          Part(
            inlineData =
              Blob(mimeType = "image/png", data = "fake-png-payload-$id-".repeat(64).toByteArray())
          )
        ),
    )

  @Test
  fun beforeModel_doesNotBlockOnSlowGcsUploads(): Unit = runBlocking {
    val uploadGate = CompletableDeferred<Unit>()
    val uploadCount = AtomicInteger(0)
    val gatedOffloader =
      object : ContentOffloader {
        override suspend fun uploadContent(
          data: ByteArray,
          contentType: String,
          path: String,
        ): String =
          withContext(Dispatchers.IO) {
            uploadCount.incrementAndGet()
            uploadGate.await()
            "gs://test-bucket/$path"
          }
      }

    val writer = InMemoryRowWriter()
    val config =
      BigQueryLoggerConfig(
        projectId = "test-project",
        datasetId = "test-dataset",
        tableName = "test-table",
        gcsBucketName = "test-bucket",
      )
    val plugin =
      BigQueryAgentAnalyticsPlugin(
        config = config,
        explicitBigQuery = mockBigQuery(),
        ioContext = Dispatchers.IO,
        timeSource = TimeSource.Monotonic,
        createRowWriter = { writer },
        createOffloader = { gatedOffloader },
      )
    try {
      val ctx = invocationContext()
      plugin.beforeRun(ctx)
      plugin.flush()
      val request = LlmRequest(contents = listOf(imageContent(1), imageContent(2), imageContent(3)))

      // beforeModel must return immediately even while GCS uploads remain blocked on uploadGate.
      val beforeModelMs =
        measureTime { plugin.beforeModel(CallbackContext(ctx), request) }.inWholeMilliseconds
      assertTrue(
        beforeModelMs < 150L,
        "Expected beforeModel() to return without awaiting GCS uploads, took ${beforeModelMs}ms.",
      )

      uploadGate.complete(Unit)
      plugin.flush()

      val llmRow = writer.rows.single { it["event_type"] == EventType.LLM_REQUEST }
      @Suppress("UNCHECKED_CAST")
      val parts = llmRow["content_parts"] as List<Map<String, Any?>>
      assertEquals(3, parts.size)
      assertEquals(3, uploadCount.get())
      assertTrue(parts.all { it["storage_mode"] == "GCS_REFERENCE" })
    } finally {
      uploadGate.complete(Unit)
      plugin.close()
    }
  }

  @Test
  fun multiTurnHistory_deduplicatesRepeatedBlobsAcrossTurns(): Unit = runBlocking {
    val uploadCount = AtomicInteger(0)
    val countingOffloader =
      object : ContentOffloader {
        override suspend fun uploadContent(
          data: ByteArray,
          contentType: String,
          path: String,
        ): String {
          uploadCount.incrementAndGet()
          return "gs://test-bucket/$path"
        }
      }

    val writer = InMemoryRowWriter()
    val config =
      BigQueryLoggerConfig(
        projectId = "test-project",
        datasetId = "test-dataset",
        tableName = "test-table",
        gcsBucketName = "test-bucket",
      )
    val plugin =
      BigQueryAgentAnalyticsPlugin(
        config = config,
        explicitBigQuery = mockBigQuery(),
        ioContext = Dispatchers.IO,
        timeSource = TimeSource.Monotonic,
        createRowWriter = { writer },
        createOffloader = { countingOffloader },
      )
    try {
      val images = listOf(imageContent(1), imageContent(2), imageContent(3))
      val turns = 5
      for (i in images.indices) {
        plugin.onUserMessage(invocationContext("inv-user-$i"), images[i])
      }
      val requestWithHistory = LlmRequest(contents = images)
      repeat(turns) { turn ->
        plugin.beforeModel(CallbackContext(invocationContext("inv-turn-$turn")), requestWithHistory)
      }
      plugin.flush()

      assertEquals(images.size, uploadCount.get())

      val llmRows = writer.rows.filter { it["event_type"] == EventType.LLM_REQUEST }
      assertEquals(turns, llmRows.size)
      for (row in llmRows) {
        @Suppress("UNCHECKED_CAST")
        val parts = row["content_parts"] as List<Map<String, Any?>>
        assertEquals(images.size, parts.size)
        assertTrue(parts.all { it["storage_mode"] == "GCS_REFERENCE" })
        assertTrue(parts.all { (it["uri"] as? String)?.startsWith("gs://test-bucket/") == true })
      }
    } finally {
      plugin.close()
    }
  }

  @Test
  fun singleRequestWithMultipleDistinctBlobs_uploadsConcurrently(): Unit = runBlocking {
    val uploadDelayMs = 200L
    val active = AtomicInteger(0)
    val maxConcurrent = AtomicInteger(0)
    val delayedOffloader =
      object : ContentOffloader {
        override suspend fun uploadContent(
          data: ByteArray,
          contentType: String,
          path: String,
        ): String =
          withContext(Dispatchers.IO) {
            val current = active.incrementAndGet()
            maxConcurrent.accumulateAndGet(current, ::maxOf)
            try {
              delay(uploadDelayMs)
              "gs://test-bucket/$path"
            } finally {
              active.decrementAndGet()
            }
          }
      }

    val request =
      LlmRequest(
        contents = listOf(imageContent(1), imageContent(2), imageContent(3), imageContent(4))
      )
    val parser = Parser(maxLength = 1000)

    val parseMs =
      measureTime {
          val parsed =
            parser.parse(request, traceId = "t", spanId = "s", offloader = delayedOffloader)
          assertEquals(4, parsed.parts.size)
        }
        .inWholeMilliseconds

    assertTrue(
      maxConcurrent.get() >= 2 && parseMs < 550L,
      "Expected 4 distinct blobs to upload concurrently (~200ms), " +
        "got parse_wall_ms=$parseMs, max_concurrent_uploads=${maxConcurrent.get()}.",
    )
  }

  @Test
  fun deduplicatingOffloader_doesNotCacheFailuresAndEvictsAtLruCap(): Unit = runBlocking {
    val attempts = AtomicInteger(0)
    val flakyDelegate =
      object : ContentOffloader {
        override suspend fun uploadContent(
          data: ByteArray,
          contentType: String,
          path: String,
        ): String {
          val call = attempts.incrementAndGet()
          if (call == 1) throw IOException("transient failure")
          return "gs://test-bucket/$path"
        }
      }

    val dedup = DeduplicatingContentOffloader(flakyDelegate, maxEntries = 2)
    val blobA = byteArrayOf(1, 2, 3)
    val blobB = byteArrayOf(4, 5, 6)
    val blobC = byteArrayOf(7, 8, 9)

    assertFailsWith<IOException> { dedup.uploadContent(blobA, "image/png", "a-1.png") }
    // Failed upload was not cached, so retry succeeds.
    val uriA = dedup.uploadContent(blobA, "image/png", "a-2.png")
    assertEquals("gs://test-bucket/a-2.png", uriA)
    assertEquals(uriA, dedup.uploadContent(blobA, "image/png", "a-3.png"))
    assertEquals(2, attempts.get())

    // Fill LRU (cap = 2): inserting B and C evicts A.
    dedup.uploadContent(blobB, "image/png", "b.png")
    dedup.uploadContent(blobC, "image/png", "c.png")
    val uriAAfterEviction = dedup.uploadContent(blobA, "image/png", "a-4.png")
    assertEquals("gs://test-bucket/a-4.png", uriAAfterEviction)
    assertEquals(5, attempts.get())
  }
}
