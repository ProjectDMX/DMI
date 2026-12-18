// Test-only sink: write each record's layout and rows to a per-rank JSONL file, discard tensors.
#pragma once

#include "record_schema.h"
#include "ring/record_sink.h"

#include <condition_variable>
#include <deque>
#include <fstream>
#include <thread>
#include <variant>

namespace dmx_host {

class TestingRecordSink final : public ring::RecordSink {
public:
    TestingRecordSink(RecordSchema schema, std::string base_folder, int64_t rank);
    ~TestingRecordSink() noexcept override;

    void submit(ring::RecordEnvelope envelope) override;
    bool flush_and_wait(Duration timeout) override;
    void rethrow_if_failed() const override;
    void close();
    const RecordSchema& schema() const { return schema_; }

protected:
    void on_engine_release() noexcept override;

private:
    using Cell = std::variant<std::string, int64_t, uint64_t, double,
                              std::vector<int64_t>>;
    using Fields = std::vector<std::pair<std::string, Cell>>;
    struct Event {
        std::string type;
        Fields fields;
        std::vector<Fields> rows;
        uint64_t sequence{0};
        bool barrier{false};
    };
    const RecordSchema schema_;
    const int64_t rank_;
    std::string path_;
    std::ofstream file_;
    int lock_fd_{-1};
    std::thread writer_;
    mutable std::mutex mutex_;
    std::mutex close_mutex_;
    std::condition_variable ready_, written_;
    std::deque<Event> queue_;  // Deliberately unbounded; contains no tensor payloads.
    std::exception_ptr failure_;
    bool closing_{false};
    uint64_t submitted_{0}, completed_{0};

    uint64_t enqueue(Event event);
    void writer_loop() noexcept;
    void write_event(const Event& event);
    void write_schema();
    static void write_string(std::ostream& out, const std::string& value);
    static void write_fields(std::ostream& out, const Fields& fields, bool leading_comma = true);
};

}  // namespace dmx_host
