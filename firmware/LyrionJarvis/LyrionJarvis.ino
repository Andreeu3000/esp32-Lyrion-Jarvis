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
static uint8_t g_gpio_modes[49] = {0}; // INPUT por defecto; conserva OUTPUT al leer.
// Perfil breve y conservador: menos divagación y menor latencia total por respuesta.
static int g_max_tokens = 48;
static float g_temperature = 0.25f;
static float g_top_p = 0.85f;
static float g_repeat_penalty = 1.08f;
static const char* g_assistant_tag = "Lyrion:";
static String g_previous_turn; // último intercambio para continuidad conversacional

// EDITA esta tabla para añadir o cambiar acciones sin tocar el motor C++.
// action: 1 = escribir GPIO, 2 = leer GPIO, 3 = información del sistema.
enum ToolTagAction : uint8_t { TAG_GPIO_WRITE=1, TAG_GPIO_READ=2, TAG_SYSTEM_INFO=3 };
struct ToolTagConfig {
    const char* tag;
    uint8_t action;
    uint8_t pin;
    uint8_t value;
    bool enabled;
    const char* reply;
};
static ToolTagConfig g_tool_tags[] = {
    {"[LED_ON]",     TAG_GPIO_WRITE, 4, 1, true, "He encendido el LED."},
    {"[LED_OFF]",    TAG_GPIO_WRITE, 4, 0, true, "He apagado el LED."},
    {"[GPIO4_READ]", TAG_GPIO_READ,  4, 0, true, "He leído el GPIO 4."},
    {"[SYSTEM_INFO]",TAG_SYSTEM_INFO,0, 0, true, "Aquí está el estado del sistema."}
};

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
        g_gpio_modes[pin]=OUTPUT;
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
        if(g_gpio_modes[pin]!=OUTPUT) pinMode((uint8_t)pin,INPUT);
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

static void dispatch_final_text(const char* text) {
    JsonDocument doc;
    doc["type"]="final";
    doc["text"]=text ? text : "";
    char buf[OUTPUT_CAPACITY + 128];
    size_t n=serializeJson(doc,buf,sizeof(buf));
    if(!n || n>=sizeof(buf)) { print_error("final_json_overflow"); return; }
    dispatch_json(buf);
}

static void dispatch_clarify(const char* question) {
    JsonDocument doc;
    doc["type"]="clarify";
    doc["question"]=question;
    char buf[384];
    size_t n=serializeJson(doc,buf,sizeof(buf));
    if(!n || n>=sizeof(buf)) { print_error("clarify_json_overflow"); return; }
    dispatch_json(buf);
}

static void dispatch_tool(const char* tool,int pin,int value,bool has_pin,bool has_value) {
    JsonDocument doc;
    doc["type"]="tool_call";
    doc["tool"]=tool;
    JsonObject args=doc["args"].to<JsonObject>();
    if(has_pin) args["pin"]=pin;
    if(has_value) args["value"]=value;
    char buf[256];
    size_t n=serializeJson(doc,buf,sizeof(buf));
    if(!n || n>=sizeof(buf)) { print_error("tool_json_overflow"); return; }
    dispatch_json(buf);
}

// Evita ejecutar etiquetas generadas durante una conversación que no pide acciones.
static bool user_requests_action(const String& original) {
    String text=original;
    text.toLowerCase();
    const char* verbs[]={"enciende","encender","prende","prender","apaga","apagar",
        "activa","activar","desactiva","desactivar","abre","abrir","cierra","cerrar",
        "lee","leer","consulta","consultar","ejecuta","ejecutar","muestra el estado"};
    for(size_t i=0;i<sizeof(verbs)/sizeof(verbs[0]);i++)
        if(text.indexOf(verbs[i])>=0) return true;
    return false;
}

// Ejecuta como máximo una etiqueta del modelo. dispatch_json vuelve a validar
// cada acción contra la allowlist, aunque el modelo emita una etiqueta inválida.
static bool execute_model_tool_tag(const char* output,const String& user_text) {
    if(!user_requests_action(user_text)) return false;
    int match=-1;
    int matches=0;
    const size_t count=sizeof(g_tool_tags)/sizeof(g_tool_tags[0]);
    for(size_t i=0;i<count;i++) {
        if(g_tool_tags[i].enabled && g_tool_tags[i].tag &&
           strstr(output,g_tool_tags[i].tag)!=nullptr) {
            match=(int)i;
            matches++;
        }
    }
    if(matches==0) return false;
    if(matches>1) {
        dispatch_clarify("He detectado varias acciones. Ejecuta una sola acción por respuesta.");
        return true;
    }
    const ToolTagConfig& t=g_tool_tags[match];
    switch(t.action) {
        case TAG_GPIO_WRITE: dispatch_tool("gpio.write",t.pin,t.value,true,true); break;
        case TAG_GPIO_READ: dispatch_tool("gpio.read",t.pin,0,true,false); break;
        case TAG_SYSTEM_INFO: dispatch_tool("system.info",0,0,false,false); break;
        default: print_error("unknown_tag_action"); return true;
    }
    dispatch_final_text(t.reply ? t.reply : "Acción procesada.");
    return true;
}

static String build_prompt(const String& user_text) {
    String prompt;
    prompt.reserve(user_text.length()+320);
    prompt += "Eres Lyrion-Jarvis, un asistente tecnológico profesional. ";
    prompt += "Habla en español correcto, natural y conversacional. ";
    prompt += "Responde con claridad, precisión y criterio; evita frases genericas y relleno. ";
    prompt += "Explica los temas tecnicos de forma ordenada y práctica. ";
    prompt += "No inventes datos: reconoce con honestidad lo que no sabes. ";
    prompt += "No generes etiquetas, llamadas a herramientas, JSON ni comandos. ";
    prompt += "Usa el intercambio anterior como contexto cuando sea relevante. ";
    prompt += "No supongas datos que no aparezcan en la conversación.\n";
    prompt += g_previous_turn;
    prompt += "Tú: ";
    prompt += user_text;
    prompt += "\n";
    prompt += g_assistant_tag;
    return prompt;
}

static int parse_gpio_pin(const String& text) {
    const char* markers[]={"gpio","pin"};
    int found=-1;
    int count=0;
    for(size_t m=0;m<2;m++) {
        int from=0;
        while(true) {
            int p=text.indexOf(markers[m],from);
            if(p<0) break;
            int i=p+(int)strlen(markers[m]);
            while(i<(int)text.length() &&
                  (text.charAt(i)==' ' || text.charAt(i)=='#' || text.charAt(i)=='=')) i++;
            if(i<(int)text.length() && isDigit(text.charAt(i))) {
                int value=0;
                while(i<(int)text.length() && isDigit(text.charAt(i))) {
                    value=value*10+(text.charAt(i)-'0');
                    i++;
                }
                found=value;
                count++;
            }
            from=p+(int)strlen(markers[m]);
        }
    }
    if(count==0) return -1;
    if(count>1) return -2;
    return found;
}

static bool route_local_tool(const String& original) {
    String text=original;
    text.toLowerCase();

    bool info_intent =
        text.indexOf("memoria libre")>=0 ||
        text.indexOf("cuanta memoria")>=0 ||
        text.indexOf("cuánta memoria")>=0 ||
        text.indexOf("psram libre")>=0 ||
        text.indexOf("estado del sistema")>=0 ||
        text.indexOf("informacion del sistema")>=0 ||
        text.indexOf("información del sistema")>=0 ||
        text.indexOf("system info")>=0;
    if(info_intent) {
        dispatch_tool("system.info",-1,0,false,false);
        return true;
    }

    bool on_intent =
        text.indexOf("enciende")>=0 || text.indexOf("prende")>=0 ||
        text.indexOf("activa")>=0 || text.indexOf("encender")>=0 ||
        text.indexOf("prender")>=0 || text.indexOf("activar")>=0 ||
        (text.indexOf("pon")>=0 && text.indexOf("alto")>=0) ||
        text.indexOf("nivel alto")>=0;
    bool off_intent =
        text.indexOf("apaga")>=0 || text.indexOf("desactiva")>=0 ||
        text.indexOf("apagar")>=0 || text.indexOf("desactivar")>=0 ||
        (text.indexOf("pon")>=0 && text.indexOf("bajo")>=0) ||
        text.indexOf("nivel bajo")>=0;
    bool read_intent =
        text.indexOf("lee")>=0 || text.indexOf("consulta")>=0 ||
        text.indexOf("que valor")>=0 || text.indexOf("qué valor")>=0 ||
        text.indexOf("estado del pin")>=0 || text.indexOf("estado del gpio")>=0 ||
        text.indexOf("nivel del pin")>=0 || text.indexOf("nivel del gpio")>=0;
    bool mentions_pin=text.indexOf("pin")>=0 || text.indexOf("gpio")>=0;
    bool mentions_led=text.indexOf("led")>=0 || text.indexOf("salida")>=0;

    bool action_verb=on_intent || off_intent ||
        text.indexOf("mueve")>=0 || text.indexOf("mover")>=0 ||
        text.indexOf("abre")>=0 || text.indexOf("abrir")>=0 ||
        text.indexOf("cierra")>=0 || text.indexOf("controla")>=0;
    bool unsupported_actuator =
        text.indexOf("motor")>=0 || text.indexOf("servo")>=0 ||
        text.indexOf("ventilador")>=0 || text.indexOf("bomba")>=0 ||
        text.indexOf("puerta")>=0;
    if(action_verb && unsupported_actuator) {
        dispatch_final_text("Esa función todavía no está habilitada. No he ejecutado ninguna acción.");
        return true;
    }

    int intent_count=(on_intent?1:0)+(off_intent?1:0)+(read_intent?1:0);
    if(intent_count>1) {
        dispatch_clarify("Haz una sola acción por mensaje: encender, apagar o leer un GPIO.");
        return true;
    }
    if(intent_count==0) return false;
    if(!mentions_pin && !mentions_led) return false;

    int pin=parse_gpio_pin(text);
    if(pin==-1) {
        dispatch_clarify("Indica un solo GPIO permitido: 4, 5, 6 o 7.");
        return true;
    }
    if(pin==-2) {
        dispatch_clarify("Indica un solo GPIO por mensaje para evitar ejecutar una acción ambigua.");
        return true;
    }
    if(!gpio_allowed((uint8_t)pin)) {
        dispatch_clarify("Ese GPIO no está habilitado. En esta placa solo están permitidos GPIO 4, 5, 6 y 7.");
        return true;
    }
    if(on_intent || off_intent) {
        dispatch_tool("gpio.write",pin,on_intent?1:0,true,true);
        return true;
    }
    if(read_intent) {
        dispatch_tool("gpio.read",pin,0,true,false);
        return true;
    }
    return false;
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
    } else if(cmd.startsWith("/max ")) {
        int v=cmd.substring(5).toInt();
        if(v>=8 && v<=96) { g_max_tokens=v; Serial.printf("[config] max_tokens=%d\n",v); }
        else Serial.println("[config] rango 8..96");
    } else if(cmd=="/fast") {
        g_temperature=0.0f; g_max_tokens=32; g_repeat_penalty=1.0f;
        Serial.println("[config] modo rapido: temp=0 max_tokens=32");
    } else if(cmd=="/chat") {
        g_temperature=0.25f; g_max_tokens=48; g_repeat_penalty=1.08f;
        Serial.println("[config] modo conversacion: temp=0.25 max_tokens=48");
    } else if(cmd=="/reset") {
        g_previous_turn="";
        Serial.println("[chat] contexto borrado");
    } else if(cmd=="/info") {
        print_memory_info();
        if(g_model_ready) Serial.printf("dim=%u hidden=%u layers=%u heads=%u/%u seq=%u vocab=%u\n",
            (unsigned)g_model.cfg.dim,(unsigned)g_model.cfg.hidden_dim,
            (unsigned)g_model.cfg.n_layers,(unsigned)g_model.cfg.n_heads,
            (unsigned)g_model.cfg.n_kv_heads,(unsigned)g_model.cfg.seq_len,
            (unsigned)g_model.cfg.vocab_size);
    } else Serial.println("[comandos] /fast | /chat | /temp <0..2> | /rep <1..2> | /max <8..96> | /reset | /info");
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
    Serial.println("Listo. Lyrion-Jarvis conversacional local, sin herramientas.");
    Serial.println("Perfil corto: /temp 0.25 | /max 48. Usa /temp 0.0 para greedy.");
}

void loop() {
    if(!g_model_ready || !Serial.available()) { delay(10); return; }
    String line=Serial.readStringUntil('\n');
    line.trim();
    if(!line.length()) return;
    if(line.startsWith("/")) { handle_local_command(line); return; }

    String prompt=build_prompt(line);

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
    else {
        String remembered_user=line;
        String remembered_reply=g_output;
        if(remembered_user.length()>80) remembered_user=remembered_user.substring(0,80);
        if(remembered_reply.length()>120)
            remembered_reply=remembered_reply.substring(remembered_reply.length()-120);
        g_previous_turn="Tú: "+remembered_user+"\nLyrion: "+remembered_reply+"\n";
        dispatch_final_text(g_output);
    }
    float elapsed=(millis()-t0)/1000.0f;
    Serial.printf("[tokens=%d | %.2f tok/s | %.1fs | PSRAM libre=%.2f MiB]\n",
      generated,elapsed>0.001f?generated/elapsed:0.0f,elapsed,ESP.getFreePsram()/1048576.0f);
}
