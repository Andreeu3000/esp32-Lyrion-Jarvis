/*
 * Lyrion-Jarvis ESP32-S3 N16R8
 * Runtime: Lyrion-X upstream C++ inference engine.
 * JSON is accumulated completely before parsing; tools are firmware-allowlisted.
 */
#include <Arduino.h>
#include <ArduinoJson.h>
#include <esp_partition.h>
#include <esp_random.h>
#include <string.h>
#include "lyrion.h"

static constexpr size_t OUTPUT_CAPACITY = 768;
static OsoModel g_model;
static bool g_model_ready = false;
static char g_output[OUTPUT_CAPACITY];
static size_t g_output_len = 0;
static bool g_output_overflow = false;
static bool g_led_state = false;
static int g_max_tokens = 96;
static float g_temperature = 0.15f;
static float g_top_p = 0.90f;
static float g_repeat_penalty = 1.15f;
static const char* g_assistant_tag = "Lyrion:";

/* Conservative default allowlist. Review against your exact board wiring. */
static bool gpio_allowed(uint8_t pin) {
    switch (pin) {
        case 4: case 5: case 6: case 7:
            return true;
        default: return false;
    }
}

static void set_rgb_led(uint8_t r, uint8_t g, uint8_t b) {
    rgbLedWrite(48, r, g, b);
    rgbLedWrite(38, r, g, b);
}

static void print_memory_info() {
    Serial.printf("PSRAM total: %.2f MiB | libre: %.2f MiB | SRAM libre: %u KiB\n",
        ESP.getPsramSize()/1048576.0f, ESP.getFreePsram()/1048576.0f,
        (unsigned)(ESP.getFreeHeap()/1024));
}

static bool load_model_from_flash() {
    if (!psramFound() || ESP.getPsramSize() < 6*1024*1024) {
        Serial.println("[ERROR] OPI PSRAM no detectada o insuficiente.");
        return false;
    }
    const esp_partition_t* part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
    if (!part) {
        Serial.println("[ERROR] No existe la particion 'model'.");
        return false;
    }
    OsoHeader hdr;
    if (esp_partition_read(part,0,&hdr,sizeof(hdr)) != ESP_OK ||
        hdr.magic != OSO_MAGIC || hdr.version != OSO_VERSION ||
        hdr.total_size < sizeof(OsoHeader) || hdr.total_size > part->size) {
        Serial.println("[ERROR] No hay un binario OSOB Q4 válido en la partición model.");
        return false;
    }
    if (hdr.vocab_size != 2048 || hdr.dim != 288 || hdr.hidden_dim != 896 ||
        hdr.n_layers != 8 || hdr.n_heads != 6 || hdr.n_kv_heads != 2 ||
        hdr.seq_len != 256 || hdr.bos_id != 2 || hdr.eos_id != 3 ||
        hdr.q4_block_size != 32) {
        Serial.println("[ERROR] Arquitectura incompatible. Se requiere Lyrion-X: dim=288 hidden=896 layers=8 heads=6/2 seq=256 BOS=2 EOS=3.");
        return false;
    }
    uint8_t* blob=(uint8_t*)oso_alloc(hdr.total_size);
    if(!blob) {
        Serial.println("[ERROR] PSRAM insuficiente para copiar el modelo.");
        return false;
    }
    size_t offset=0;
    while(offset<hdr.total_size) {
        size_t n=hdr.total_size-offset;
        if(n>65536) n=65536;
        if(esp_partition_read(part,offset,blob+offset,n)!=ESP_OK) {
            oso_free(blob);
            Serial.println("[ERROR] Lectura de Flash fallida.");
            return false;
        }
        offset+=n;
        vTaskDelay(1);
    }
    if(!oso_init_from_buffer(&g_model,blob,hdr.total_size)) {
        oso_destroy(&g_model);  // libera también el blob y las asignaciones parciales
        Serial.println("[ERROR] oso_init_from_buffer fallo; modelo rechazado.");
        return false;
    }
    bool role_found=false;
    for(uint32_t i=0;i<g_model.cfg.vocab_size;i++) {
        if(g_model.vocab[i].type==4 && strcmp(g_model.vocab[i].text,"Lyrion:")==0) {
            g_assistant_tag="Lyrion:";
            role_found=true;
            break;
        }
    }
    if(!role_found) {
        oso_destroy(&g_model);
        Serial.println("[ERROR] El tokenizer no contiene el token especial Lyrion:.");
        return false;
    }
    Serial.printf("[OK] Modelo: capas=%u dim=%u contexto=%u vocab=%u\n",
        (unsigned)g_model.cfg.n_layers,(unsigned)g_model.cfg.dim,
        (unsigned)g_model.cfg.seq_len,(unsigned)g_model.cfg.vocab_size);
    print_memory_info();
    return true;
}

static bool capture_callback(const char* piece,int,void*) {
    size_t n=strlen(piece);
    if(g_output_len+n>=OUTPUT_CAPACITY) {
        g_output_overflow=true;
        return false;
    }
    memcpy(g_output+g_output_len,piece,n);
    g_output_len+=n;
    g_output[g_output_len]='\0';
    g_led_state=!g_led_state;
    set_rgb_led(g_led_state?0:0,g_led_state?24:0,g_led_state?40:0);
    return true;
}

static void print_error(const char* code) {
    Serial.print("{\"type\":\"error\",\"code\":\"");
    Serial.print(code);
    Serial.println("\"}");
}

static bool has_exact_keys(JsonObjectConst obj,const char* const* keys,size_t count) {
    if(obj.size()!=count) return false;
    for(size_t i=0;i<count;i++) if(!obj.containsKey(keys[i])) return false;
    return true;
}

static void dispatch_json(const char* raw) {
    JsonDocument doc;
    if(deserializeJson(doc,raw) || !doc.is<JsonObject>()) {
        Serial.println("[raw] ");
        Serial.println(raw);
        print_error("invalid_json"); return;
    }
    JsonObjectConst root=doc.as<JsonObjectConst>();
    const char* type=root["type"] | "";

    if(strcmp(type,"final")==0) {
        static const char* const keys[]={"type","text"};
        if(!has_exact_keys(root,keys,2) || !root["text"].is<const char*>()) {
            print_error("invalid_final"); return;
        }
        Serial.println(raw); return;
    }
    if(strcmp(type,"clarify")==0) {
        static const char* const keys[]={"type","question"};
        if(!has_exact_keys(root,keys,2) || !root["question"].is<const char*>()) {
            print_error("invalid_clarify"); return;
        }
        Serial.println(raw); return;
    }
    if(strcmp(type,"tool_call")!=0) {
        print_error("unsupported_type"); return;
    }
    static const char* const root_keys[]={"type","tool","args"};
    if(!has_exact_keys(root,root_keys,3) || !root["tool"].is<const char*>() ||
       !root["args"].is<JsonObject>()) {
        print_error("invalid_tool_call"); return;
    }
    const char* tool=root["tool"];
    JsonObjectConst args=root["args"].as<JsonObjectConst>();

    if(strcmp(tool,"gpio.write")==0) {
        static const char* const keys[]={"pin","value"};
        if(!has_exact_keys(args,keys,2) || !args["pin"].is<int>() || !args["value"].is<int>()) {
            print_error("invalid_gpio_write_args"); return;
        }
        int pin=args["pin"].as<int>(), value=args["value"].as<int>();
        if(pin<0 || pin>48 || !gpio_allowed((uint8_t)pin) || (value!=0 && value!=1)) {
            print_error("gpio_not_allowed"); return;
        }
        pinMode((uint8_t)pin,OUTPUT);
        digitalWrite((uint8_t)pin,value);
        Serial.printf("{\"type\":\"tool_result\",\"tool\":\"gpio.write\",\"ok\":true,\"data\":{\"pin\":%d,\"value\":%d}}\n",pin,value);
        return;
    }
    if(strcmp(tool,"gpio.read")==0) {
        static const char* const keys[]={"pin"};
        if(!has_exact_keys(args,keys,1) || !args["pin"].is<int>()) {
            print_error("invalid_gpio_read_args"); return;
        }
        int pin=args["pin"].as<int>();
        if(pin<0 || pin>48 || !gpio_allowed((uint8_t)pin)) {
            print_error("gpio_not_allowed"); return;
        }
        pinMode((uint8_t)pin,INPUT);
        int value=digitalRead((uint8_t)pin);
        Serial.printf("{\"type\":\"tool_result\",\"tool\":\"gpio.read\",\"ok\":true,\"data\":{\"pin\":%d,\"value\":%d}}\n",pin,value);
        return;
    }
    if(strcmp(tool,"system.info")==0) {
        if(args.size()!=0) { print_error("system_info_args_must_be_empty"); return; }
        Serial.printf("{\"type\":\"tool_result\",\"tool\":\"system.info\",\"ok\":true,\"data\":{\"psram_free\":%u,\"heap_free\":%u}}\n",
            (unsigned)ESP.getFreePsram(),(unsigned)ESP.getFreeHeap());
        return;
    }
    print_error("tool_not_allowed");
}

static void handle_local_command(const String& cmd) {
    if(cmd.startsWith("/temp ")) {
        float v=cmd.substring(6).toFloat();
        if(v>=0.0f && v<=2.0f) { g_temperature=v; Serial.printf("[config] temp=%.2f\n",v); }
        else Serial.println("[config] rango 0.0..2.0");
    } else if(cmd.startsWith("/rep ")) {
        float v=cmd.substring(5).toFloat();
        if(v>=1.0f && v<=2.0f) { g_repeat_penalty=v; Serial.printf("[config] rep=%.2f\n",v); }
        else Serial.println("[config] rango 1.0..2.0");
    } else if(cmd=="/info") {
        print_memory_info();
        if(g_model_ready) Serial.printf("dim=%u hidden=%u layers=%u heads=%u/%u seq=%u vocab=%u\n",
            (unsigned)g_model.cfg.dim,(unsigned)g_model.cfg.hidden_dim,
            (unsigned)g_model.cfg.n_layers,(unsigned)g_model.cfg.n_heads,
            (unsigned)g_model.cfg.n_kv_heads,(unsigned)g_model.cfg.seq_len,
            (unsigned)g_model.cfg.vocab_size);
    } else Serial.println("[comandos] /temp <0..2> | /rep <1..2> | /info");
}

void setup() {
    Serial.begin(115200);
    unsigned long start=millis();
    while(!Serial && millis()-start<3000) delay(10);
    delay(250);
    Serial.println("\n=== LYRION-JARVIS | ESP32-S3 N16R8 ===");
    g_model_ready=load_model_from_flash();
    if(!g_model_ready) {
        set_rgb_led(40,0,0);
        Serial.println("Firmware compilado; falta instalar un modelo OSOB compatible en particion model.");
        return;
    }
    uint64_t seed=((uint64_t)esp_random()<<32)^esp_random()^micros();
    g_model.rng_state=seed?seed:123456789ULL;
    set_rgb_led(0,40,0); delay(200); set_rgb_led(0,0,0);
    Serial.println("Listo. Envia una instruccion; la salida esperada es JSON compacto.");
}

void loop() {
    if(!g_model_ready || !Serial.available()) { delay(10); return; }
    String line=Serial.readStringUntil('\n');
    line.trim();
    if(!line.length()) return;
    if(line.startsWith("/")) { handle_local_command(line); return; }

    String prompt="Sistema: Devuelve exactamente un objeto JSON compacto en una sola linea. "
      "Formatos: {\\"type\\":\\"final\\",\\"text\\":\\"...\\"}, "
      "{\\"type\\":\\"tool_call\\",\\"tool\\":\\"gpio.write\\",\\"args\\":{\\"pin\\":4,\\"value\\":1}}, "
      "{\\"type\\":\\"tool_call\\",\\"tool\\":\\"gpio.read\\",\\"args\\":{\\"pin\\":4}}, "
      "{\\"type\\":\\"tool_call\\",\\"tool\\":\\"system.info\\",\\"args\\":{}}, "
      "{\\"type\\":\\"clarify\\",\\"question\\":\\"...\\"}. "
      "GPIO permitidos: 4,5,6,7. No uses markdown ni texto fuera del JSON. No inventes resultados.\\nTú: "+line+"\\n"+String(g_assistant_tag);

    g_output_len=0; g_output_overflow=false; g_output[0]='\0';
    OsoGenParams params;
    params.max_tokens=g_max_tokens;
    params.temperature=g_temperature;
    params.top_p=g_top_p;
    params.repeat_penalty=(g_temperature>0.0f)?g_repeat_penalty:1.0f;
    params.stop_str1="Tú:";
    params.stop_str2="\n";
    int generated=0;
    set_rgb_led(25,0,40);
    unsigned long t0=millis();
    int status=oso_generate(&g_model,prompt.c_str(),&params,capture_callback,nullptr,&generated);
    set_rgb_led(0,0,0);
    if(status!=0 || g_output_overflow || !g_output_len)
        print_error(g_output_overflow?"output_too_long":"generation_failed");
    else dispatch_json(g_output);
    float elapsed=(millis()-t0)/1000.0f;
    Serial.printf("[tokens=%d | %.2f tok/s | %.1fs | PSRAM libre=%.2f MiB]\n",
      generated,elapsed>0.001f?generated/elapsed:0.0f,elapsed,ESP.getFreePsram()/1048576.0f);
}
