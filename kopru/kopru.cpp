// KÖPRÜ
// Lonca kabuğu ile llama.cpp arasındaki kapı. Kabuk iki şey bilir: cagir(ad, veri) ve olay(ad, veri). Veriler JSON'dur.
//
//   bilgi   {}                                          -> { surum, llama, acik, yol }
//   ac      { yol, baglam?, is? }                       -> { tamam, ms }          olay: "yukleniyor" { yuzde }
//   uret    { no, mesajlar:[{role,content}], enCok?, sicaklik?, top_k?, top_p?, min_p?, tekrar?, varlik?, tohum? }
//                                                       -> { metin, bitis, parca, girdi, hazirdan, ilkMs, hiz }   olay: "parca" { no, m }
//   olc     { isler:[2,3,4] }                          -> { is, sonuc:[{is,hiz}] }   en hızlı çekirdek sayısını bulur ve ona geçer
//   dur     { no }                                      -> { tamam }              (uret sürerken başka iş parçacığından gelir)
//   kapat   {}                                          -> { tamam }
// Hata olursa { hata } döner; uygulama kapanmaz.
#include <jni.h>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>
#include "llama.h"
#include "nlohmann/json.hpp"
#if defined(__ANDROID__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif

using json = nlohmann::json;
static const char * SURUM = "1";

namespace {
std::mutex kilit;                       // aynı anda tek iş: aç, üret ya da kapat
llama_model * model = nullptr;
llama_context * baglam = nullptr;
std::string acikYol, sablon;
std::vector<llama_token> bellekte;      // modelin belleğinde duran yazı; aynı başlayan konuşma baştan okunmaz
std::atomic<long> durdurulan{-1}, simdiki{-1};

double an() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- Java yazısı <-> UTF-8 (Java'nın kendi biçimi emojileri bozar, bu yüzden elle çevrilir) ----
std::string oku(JNIEnv * e, jstring s) {
    if (!s) return "";
    const jsize n = e->GetStringLength(s);
    std::vector<jchar> h(n);
    e->GetStringRegion(s, 0, n, h.data());
    std::string c;
    c.reserve(n * 2);
    for (jsize i = 0; i < n; i++) {
        uint32_t k = h[i];
        if (k >= 0xD800 && k < 0xDC00 && i + 1 < n && h[i + 1] >= 0xDC00 && h[i + 1] < 0xE000) k = 0x10000 + ((k - 0xD800) << 10) + (h[++i] - 0xDC00);
        else if (k >= 0xD800 && k < 0xE000) k = 0xFFFD;
        if (k < 0x80) c += (char) k;
        else if (k < 0x800) { c += (char) (0xC0 | k >> 6); c += (char) (0x80 | (k & 63)); }
        else if (k < 0x10000) { c += (char) (0xE0 | k >> 12); c += (char) (0x80 | (k >> 6 & 63)); c += (char) (0x80 | (k & 63)); }
        else { c += (char) (0xF0 | k >> 18); c += (char) (0x80 | (k >> 12 & 63)); c += (char) (0x80 | (k >> 6 & 63)); c += (char) (0x80 | (k & 63)); }
    }
    return c;
}
// Çıkan JSON yalnızca ASCII'dir (ş -> \u015f), bu yüzden NewStringUTF güvenlidir
jstring yaz(JNIEnv * e, const json & j) { return e->NewStringUTF(j.dump(-1, ' ', true, json::error_handler_t::replace).c_str()); }

struct Olay {
    JNIEnv * e; jclass s; jmethodID m;
    Olay(JNIEnv * env, jclass sinif) : e(env), s(sinif), m(env->GetStaticMethodID(sinif, "olay", "(Ljava/lang/String;Ljava/lang/String;)V")) { if (!m) e->ExceptionClear(); }
    void operator()(const char * ad, const json & veri) const {
        if (!m) return;
        jstring a = e->NewStringUTF(ad), v = yaz(e, veri);
        e->CallStaticVoidMethod(s, m, a, v);
        if (e->ExceptionCheck()) e->ExceptionClear();
        e->DeleteLocalRef(a); e->DeleteLocalRef(v);
    }
};

// Yarım kalmış harfi bekletir: tam olan kısmın uzunluğu
size_t tamHarf(const std::string & s) {
    size_t n = s.size(), i = n;
    while (i > 0 && n - i < 4) {
        const unsigned char c = (unsigned char) s[--i];
        if ((c & 0xC0) == 0x80) continue;
        const size_t boy = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        return i + boy <= n ? n : i;
    }
    return n;
}

void kapatIc() {
    if (baglam) llama_free(baglam);
    if (model) llama_model_free(model);
    baglam = nullptr; model = nullptr; acikYol.clear(); sablon.clear(); bellekte.clear();
}

bool iptalMi(void *) { return simdiki >= 0 && durdurulan == simdiki; }

json ac(const json & v, const Olay & olay) {
    std::lock_guard<std::mutex> g(kilit);
    const std::string yol = v.at("yol");
    if (model && yol == acikYol) return {{"tamam", true}, {"ms", 0}};
    kapatIc();
#if defined(__ANDROID__) && defined(__aarch64__)
    // HWCAP_ASIMDDP ve HWCAP2_I8MM: motor bu komutlarla derlendi, olmayan işlemcide çöker
    if (!(getauxval(AT_HWCAP) & (1UL << 20)) || !(getauxval(AT_HWCAP2) & (1UL << 13))) return {{"hata", "Bu telefonun işlemcisi motorun kullandığı komutları bilmiyor"}};
#endif
    const double t = an();
    struct Yuk { const Olay * o; int son; } yuk{&olay, -1};
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.progress_callback_user_data = &yuk;
    mp.progress_callback = [](float o, void * u) { auto * y = (Yuk *) u; const int p = (int) (o * 100); if (p / 5 != y->son / 5 || y->son < 0) { y->son = p; (*y->o)("yukleniyor", {{"yuzde", p}}); } return true; };
    model = llama_model_load_from_file(yol.c_str(), mp);
    if (!model) return {{"hata", "Dil modeli açılamadı, dosya bozuk ya da bellek yetmedi"}};
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = v.value("baglam", 4096);
    cp.n_batch = 512; cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = v.value("is", 4);
    cp.swa_full = true;                 // konuşmanın ortak başını saklayabilmek için
    cp.no_perf = true;
    cp.abort_callback = iptalMi;
    baglam = llama_init_from_model(model, cp);
    if (!baglam) { kapatIc(); return {{"hata", "Bellek yetmedi"}}; }
    const char * s = llama_model_chat_template(model, nullptr);
    sablon = s ? s : "chatml";
    acikYol = yol;
    return {{"tamam", true}, {"ms", (int) (an() - t)}};
}

json olc(const json & v) {
    std::lock_guard<std::mutex> g(kilit);
    if (!baglam) return {{"hata", "Model açık değil"}};
    llama_memory_t bellek = llama_get_memory(baglam);
    llama_token x = llama_vocab_bos(llama_model_get_vocab(model));
    if (x < 0) x = 0;
    json sonuc = json::array();
    int enIyi = 0;
    double enHizli = 0;
    for (const int n : v.at("isler").get<std::vector<int>>()) {
        if (n < 1 || n > 16) continue;
        llama_memory_clear(bellek, true);
        llama_set_n_threads(baglam, n, n);
        if (llama_decode(baglam, llama_batch_get_one(&x, 1))) break;   // ilki ısınmadır, sayılmaz
        const double t = an();
        int k = 0;
        while (k < 24 && an() - t < 3000) { if (llama_decode(baglam, llama_batch_get_one(&x, 1))) break; k++; }
        const double hiz = k * 1000.0 / (an() - t);
        sonuc.push_back({{"is", n}, {"hiz", hiz}});
        if (hiz > enHizli) { enHizli = hiz; enIyi = n; }
    }
    llama_memory_clear(bellek, true);
    bellekte.clear();
    if (!enIyi) return {{"hata", "Hız ölçülemedi"}};
    llama_set_n_threads(baglam, enIyi, enIyi);
    return {{"is", enIyi}, {"sonuc", sonuc}};
}

std::string metneCevir(const json & mesajlar) {
    std::vector<std::string> d;
    std::vector<llama_chat_message> l;
    d.reserve(mesajlar.size() * 2);
    size_t boy = 0;
    for (const auto & m : mesajlar) { d.push_back(m.at("role")); d.push_back(m.at("content")); boy += d.back().size() + 64; }
    for (size_t i = 0; i < d.size(); i += 2) l.push_back({d[i].c_str(), d[i + 1].c_str()});
    std::string c(boy * 2 + 256, '\0');
    int n = llama_chat_apply_template(sablon.c_str(), l.data(), l.size(), true, &c[0], (int) c.size());
    if (n > (int) c.size()) { c.resize(n); n = llama_chat_apply_template(sablon.c_str(), l.data(), l.size(), true, &c[0], n); }
    if (n < 0) throw std::runtime_error("Bu modelin konuşma biçimi tanınmadı");
    c.resize(n);
    if (sablon.find("enable_thinking") != std::string::npos) c += "<think>\n\n</think>\n\n";   // uzun uzun düşünmeden cevap versin
    return c;
}

json uret(const json & v, const Olay & olay) {
    const long no = v.at("no");
    std::lock_guard<std::mutex> g(kilit);
    if (!baglam) return {{"hata", "Model açık değil"}};
    if (durdurulan == no) return {{"metin", ""}, {"bitis", "durdu"}};
    struct Simdi { Simdi(long n) { simdiki = n; } ~Simdi() { simdiki = -1; } } simdi(no);
    const double t0 = an();
    const llama_vocab * sozluk = llama_model_get_vocab(model);
    const std::string girdi = metneCevir(v.at("mesajlar"));
    // Gemma şablonu <bos> yazmaz, tokenize ekler
    std::vector<llama_token> t(girdi.size() + 8);
    int n = llama_tokenize(sozluk, girdi.data(), (int) girdi.size(), t.data(), (int) t.size(), true, true);
    if (n <= 0) return {{"hata", "Yazı okunamadı"}};
    t.resize(n);
    const int yer = (int) llama_n_ctx(baglam);
    if (n + 16 > yer) return {{"hata", "uzun"}, {"girdi", n}, {"yer", yer}};
    const int enCok = std::min(v.value("enCok", 400), yer - n - 1);

    llama_memory_t bellek = llama_get_memory(baglam);
    size_t ortak = 0;
    while (ortak < bellekte.size() && ortak + 1 < t.size() && bellekte[ortak] == t[ortak]) ortak++;
    if (!llama_memory_seq_rm(bellek, 0, (llama_pos) ortak, -1)) { llama_memory_clear(bellek, true); ortak = 0; }
    bellekte.resize(ortak);

    auto isle = [&](llama_token * p, int k) {
        const int s = llama_decode(baglam, llama_batch_get_one(p, k));
        if (s == 0) { bellekte.insert(bellekte.end(), p, p + k); return 0; }
        llama_memory_clear(bellek, true); bellekte.clear();     // yarıda kaldı: bellek güvenilmez, sonraki söz baştan okunur
        return s;
    };
    const json durdu = {{"metin", ""}, {"bitis", "durdu"}};
    for (int i = (int) ortak; i < n; i += 512) {
        const int s = isle(t.data() + i, std::min(512, n - i));
        if (s == 2 || durdurulan == no) return durdu;
        if (s) return {{"hata", "Model yazıyı işleyemedi (" + std::to_string(s) + ")"}};
    }

    struct Secici { llama_sampler * s = llama_sampler_chain_init(llama_sampler_chain_default_params()); ~Secici() { llama_sampler_free(s); } } secici;
    const float sicaklik = v.value("sicaklik", 0.7f);
    auto kat = [&](llama_sampler * x) { llama_sampler_chain_add(secici.s, x); };
    kat(llama_sampler_init_top_k(v.value("top_k", 64)));
    kat(llama_sampler_init_penalties(llama_vocab_n_tokens(sozluk), 64, v.value("tekrar", 1.05f), 0.0f, v.value("varlik", 0.6f)));
    if (sicaklik <= 0) kat(llama_sampler_init_greedy());
    else {
        kat(llama_sampler_init_top_p(v.value("top_p", 0.95f), 1));
        kat(llama_sampler_init_min_p(v.value("min_p", 0.02f), 1));
        kat(llama_sampler_init_temp(sicaklik));
        kat(llama_sampler_init_dist(v.value("tohum", LLAMA_DEFAULT_SEED)));
    }

    std::string metin, bekleyen;
    std::string bitis = "uzadi";
    int parca = 0;
    double ilk = 0, son = 0;
    auto yolla = [&](bool hepsi) {
        const size_t k = hepsi ? bekleyen.size() : tamHarf(bekleyen);
        if (!k) return;
        olay("parca", {{"no", no}, {"m", bekleyen.substr(0, k)}});
        bekleyen.erase(0, k);
        son = an();
    };
    while (parca < enCok) {
        llama_token x = llama_sampler_sample(secici.s, baglam, -1);
        if (!ilk) ilk = an();
        if (llama_vocab_is_eog(sozluk, x)) { bitis = "bitti"; break; }
        char h[256];
        int k = llama_token_to_piece(sozluk, x, h, sizeof(h), 0, false);
        if (k > 0) { metin.append(h, k); bekleyen.append(h, k); }
        parca++;
        if (an() - son > 60) yolla(false);
        const int s = isle(&x, 1);
        if (s == 2 || durdurulan == no) { bitis = "durdu"; break; }
        if (s) { bitis = "hata"; break; }
    }
    yolla(true);
    const double sure = an() - ilk;
    return {{"metin", metin}, {"bitis", bitis}, {"parca", parca}, {"girdi", n}, {"hazirdan", ortak}, {"ilkMs", (int) (ilk - t0)}, {"hiz", parca > 1 && sure > 0 ? parca * 1000.0 / sure : 0.0}};
}
} // namespace

extern "C" JNIEXPORT jstring JNICALL Java_com_drtyl_kabuk_YerliKopru_surum(JNIEnv * e, jclass) { return e->NewStringUTF(SURUM); }

extern "C" JNIEXPORT jstring JNICALL Java_com_drtyl_kabuk_YerliKopru_cagir(JNIEnv * e, jclass s, jstring jad, jstring jveri) {
    static std::once_flag bir;
    std::call_once(bir, [] { llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr); llama_backend_init(); });
    try {
        const std::string ad = oku(e, jad), m = oku(e, jveri);
        const json v = m.empty() ? json::object() : json::parse(m);
        const Olay olay(e, s);
        if (ad == "bilgi") { std::unique_lock<std::mutex> g(kilit, std::try_to_lock); return yaz(e, {{"surum", SURUM}, {"llama", llama_version()}, {"mesgul", !g.owns_lock()}, {"acik", g.owns_lock() ? json(model != nullptr) : json(nullptr)}, {"yol", g.owns_lock() ? acikYol : ""}}); }
        if (ad == "ac") return yaz(e, ac(v, olay));
        if (ad == "olc") return yaz(e, olc(v));
        if (ad == "uret") return yaz(e, uret(v, olay));
        if (ad == "dur") { durdurulan = v.at("no").get<long>(); return yaz(e, {{"tamam", true}}); }
        if (ad == "kapat") { std::lock_guard<std::mutex> g(kilit); kapatIc(); return yaz(e, {{"tamam", true}}); }
        return yaz(e, {{"hata", "Motor bu işi bilmiyor: " + ad}});
    } catch (const std::exception & h) { return yaz(e, {{"hata", h.what()}}); }
}
