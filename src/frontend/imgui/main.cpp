#include "frontend/imgui_ui.hpp"
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <GLFW/glfw3.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <filesystem>
#include <sys/stat.h>
namespace fs = std::filesystem;
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <direct.h>
#endif

static_assert(sizeof(ImDrawIdx) == 4,
              "Dense feature rendering requires the repository-built 32-bit-index ImGui library");

static std::vector<std::string> splitString(const std::string& s, char delimiter) {
    std::vector<std::string> tokens;
    std::string token;
    std::istringstream tokenStream(s);
    while (std::getline(tokenStream, token, delimiter)) {
        size_t first = token.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        size_t last = token.find_last_not_of(" \t\r\n");
        tokens.push_back(token.substr(first, (last - first + 1)));
    }
    return tokens;
}

int main(int argc, char** argv) {
    try {
        std::string screenshot, test_pair, test_multi, test_folder_nav, test_features_mask;
        int max_frames = 0, threads = 8, page_req = -1;
        bool is_english = false, exit_after_run = false;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                std::cout << "edgeMatching (Dear ImGui)\n"
                          << "--frames N                       Exit after N frames\n"
                          << "--screenshot PNG                 Save screenshot PNG before exit\n"
                          << "--threads N                      Matching worker threads (default: 8)\n"
                          << "--test-pair \"tpl;src;out\"        Run test on single template/scene pair\n"
                          << "--test-multi \"tpls;src;out\"      Run test on multiple templates (comma-separated)\n"
                          << "--test-features-mask \"tpl;src\"   Verify feature visibility and mask erasing\n"
                          << "--test-folder-nav \"tpl;folder\"   Verify non-auto-matching folder navigation\n"
                          << "--exit-after-run                 Exit immediately after headless test\n"
                          << "--lang zh|en (--zh / --en)       UI language\n";
                return 0;
            } else if (arg == "--en" || arg == "--english") {
                is_english = true;
            } else if (arg == "--zh") {
                is_english = false;
            } else if (arg == "--exit-after-run") {
                exit_after_run = true;
            } else if (arg == "--page" && i + 1 < argc) {
                page_req = std::stoi(argv[++i]);
            } else if (arg == "--lang" && i + 1 < argc) {
                std::string val = argv[++i];
                is_english = (val == "en" || val == "EN" || val == "english");
            } else if (arg == "--threads" && i + 1 < argc) {
                threads = std::stoi(argv[++i]);
            } else if (arg == "--frames" && i + 1 < argc) {
                max_frames = std::stoi(argv[++i]);
            } else if (arg == "--screenshot" && i + 1 < argc) {
                screenshot = argv[++i];
            } else if (arg == "--test-pair" && i + 1 < argc) {
                test_pair = argv[++i];
            } else if (arg == "--test-multi" && i + 1 < argc) {
                test_multi = argv[++i];
            } else if (arg == "--test-folder-nav" && i + 1 < argc) {
                test_folder_nav = argv[++i];
            } else if (arg == "--test-features-mask" && i + 1 < argc) {
                test_features_mask = argv[++i];
            } else {
                throw std::runtime_error("Unknown or incomplete option: " + arg);
            }
        }

        cv::setNumThreads(1);
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif

        if (exit_after_run && (!test_pair.empty() || !test_multi.empty() ||
                               !test_folder_nav.empty() || !test_features_mask.empty())) {
            Client client;
            client.is_english = is_english;
            client.threads = threads;

            if (!test_features_mask.empty()) {
                auto parts = splitString(test_features_mask, ';');
                if (parts.size() < 2) throw std::runtime_error("Usage: --test-features-mask \"tpl;src\"");
                if (!client.loadTemplateImage(parts[0])) throw std::runtime_error("Failed to load template");
                if (client.isShowTemplateFeatures()) {
                    throw std::runtime_error("Features must NOT be visible before Create/Load Model");
                }
                if (client.featureCount() != 0) {
                    throw std::runtime_error("Features must be empty right after loading image");
                }
                std::cout << "[PASS] Image loaded without showing green feature points.\n";

                if (!client.create()) throw std::runtime_error("Failed to create template");
                if (!client.isShowTemplateFeatures() || client.featureCount() == 0) {
                    throw std::runtime_error("Features must be visible after create()");
                }
                size_t full_features = client.featureCount();
                std::cout << "[PASS] create() displays " << full_features << " green feature points.\n";

                cv::Mat raw = cv::imread(parts[0], cv::IMREAD_GRAYSCALE);
                cv::Mat test_mask(raw.size(), CV_8UC1, cv::Scalar(255));
                test_mask(cv::Rect(0, 0, test_mask.cols, test_mask.rows / 2)).setTo(0);
                std::string mask_save_file = (fs::temp_directory_path() / "edgeMatching_test_mask.png").string();
                cv::imwrite(mask_save_file, test_mask);
                if (!client.loadMaskImage(mask_save_file)) throw std::runtime_error("loadMaskImage failed");
                std::string mask_saved_file = (fs::temp_directory_path() / "edgeMatching_test_mask_saved.png").string();
                if (!client.saveMaskImage(mask_saved_file)) {
                    throw std::runtime_error("saveMaskImage failed");
                }
                client.setRoiRect(10, 12, std::max(16, raw.cols / 2), std::max(16, raw.rows / 2));
                std::string roi_save_file = (fs::temp_directory_path() / "edgeMatching_test_roi_raw.png").string();
                if (!client.saveRoiImageTo(roi_save_file)) {
                    throw std::runtime_error("saveRoiImageTo failed");
                }
                cv::Mat saved_roi = cv::imread(roi_save_file, cv::IMREAD_UNCHANGED);
                if (saved_roi.empty() || saved_roi.cols != std::max(16, raw.cols / 2)) {
                    throw std::runtime_error("Saved ROI raw image dimensions mismatch");
                }
                client.setRoiRect(0, 0, raw.cols, raw.rows);
                size_t preview_active = client.activeFeatureCount();
                client.paintMaskAt(raw.cols / 2, raw.rows / 4, std::max(8, raw.cols / 3), true);
                if (client.activeFeatureCount() < preview_active) {
                    throw std::runtime_error("Un-erase reduced active features");
                }
                if (!client.loadMaskImage(mask_save_file)) throw std::runtime_error("reload mask failed");
                if (!client.create()) throw std::runtime_error("Failed to create template with mask");
                if (client.modelCount() != 1) {
                    throw std::runtime_error("create() should update current model in-place");
                }
                size_t masked_features = client.featureCount();
                if (masked_features >= full_features) {
                    throw std::runtime_error("Mask did not exclude features in erased region");
                }
                std::cout << "[PASS] Mask excluded features (" << masked_features << " < " << full_features << ").\n";

                client.clearMask();
                if (!client.create()) throw std::runtime_error("Failed to re-create full template");
                if (!client.loadSourceImage(parts[1])) throw std::runtime_error("Failed to load source image");
                if (!client.match() || client.count() == 0) {
                    throw std::runtime_error("Single template match failed");
                }
                std::cout << "[PASS] Single template match found " << client.count() << " targets.\n";
                std::cout << "ALL_TEMPLATE_FEATURES_AND_MASK_TESTS_PASSED\n";
                return 0;
            }

            if (!test_folder_nav.empty()) {
                auto parts = splitString(test_folder_nav, ';');
                if (parts.size() < 2) throw std::runtime_error("Usage: --test-folder-nav \"tpl;folder\"");
                if (!client.loadTemplateImage(parts[0]) || !client.create()) {
                    throw std::runtime_error("Failed to load or create template: " + parts[0]);
                }
                if (!client.loadSceneFolder(parts[1]) || client.sceneFolderCount() == 0) {
                    throw std::runtime_error("Failed to load scene folder: " + parts[1]);
                }
                if (client.count() != 0) {
                    throw std::runtime_error("Folder load should not auto-match before clicking Match");
                }
                size_t init_idx = client.sceneFolderIndex();
                client.nextSceneImage();
                if (client.count() != 0) throw std::runtime_error("nextSceneImage should not auto-match");
                if (client.sceneFolderCount() > 1 && client.sceneFolderIndex() != init_idx + 1) {
                    throw std::runtime_error("nextSceneImage failed to advance index");
                }
                client.prevSceneImage();
                if (client.count() != 0 || client.sceneFolderIndex() != init_idx) {
                    throw std::runtime_error("prevSceneImage failed or auto-matched");
                }
                if (!client.match()) throw std::runtime_error("Explicit match after folder navigation failed");
                client.prevSceneImage();
                if (client.count() != 0) {
                    throw std::runtime_error("prevSceneImage should clear previous match results");
                }
                std::string single_file = client.sceneFolderFiles().front();
                if (!client.loadSourceImage(single_file) || client.sceneFolderCount() != 0) {
                    throw std::runtime_error("Single image selection must clear folder navigation state");
                }
                client.nextSceneImage();
                client.prevSceneImage();
                if (client.sceneFolderCount() != 0) {
                    throw std::runtime_error("Single image mode must not allow folder switching");
                }
                std::cout << "TEST_FOLDER_NAV_SUCCESSFUL\n";
                return 0;
            }

            if (!test_pair.empty()) {
                auto parts = splitString(test_pair, ';');
                if (parts.size() < 3) throw std::runtime_error("Usage: --test-pair \"tpl;src;out.png\"");
                if (!client.loadTemplateImage(parts[0]) || !client.create()) {
                    throw std::runtime_error("Failed to load or create template: " + parts[0]);
                }
                if (!client.loadSourceImage(parts[1])) {
                    throw std::runtime_error("Failed to load source image: " + parts[1]);
                }
                if (!client.match()) throw std::runtime_error("Matching failed for test pair");
                if (!client.save(parts[2], "")) {
                    throw std::runtime_error("Failed to save result image: " + parts[2]);
                }
                std::cout << "Test pair passed: " << client.count() << " matches saved to " << parts[2] << '\n';
            }

            if (!test_multi.empty()) {
                auto parts = splitString(test_multi, ';');
                if (parts.size() < 3) throw std::runtime_error("Usage: --test-multi \"tpl1,tpl2;src;out.png\"");
                auto tpls = splitString(parts[0], ',');
                for (const auto& tpl_file : tpls) {
                    if (!client.loadTemplateImage(tpl_file) || !client.create()) {
                        throw std::runtime_error("Failed to load or create template: " + tpl_file);
                    }
                }
                if (!client.loadSourceImage(parts[1])) {
                    throw std::runtime_error("Failed to load source image: " + parts[1]);
                }
                if (!client.multiMatch()) throw std::runtime_error("Multi-model matching failed");
                if (!client.save(parts[2], "")) {
                    throw std::runtime_error("Failed to save result image: " + parts[2]);
                }
                std::cout << "Test multi passed: " << client.count() << " matches from "
                          << client.modelCount() << " models saved to " << parts[2] << '\n';
            }
            return 0;
        }

        glfwSetErrorCallback([](int error, const char* description) {
            std::cerr << "GLFW " << error << ": " << description << '\n';
        });
        if (!glfwInit()) {
            throw std::runtime_error("Cannot initialize GLFW. A working desktop/X11 display is required.");
        }
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);

        int workX = 0, workY = 0, workWidth = 1280, workHeight = 800;
        if (auto* monitor = glfwGetPrimaryMonitor()) {
            glfwGetMonitorWorkarea(monitor, &workX, &workY, &workWidth, &workHeight);
        }
        const int width = std::min(workWidth - 40, std::max(1080, int(workWidth * 0.65)));
        const int height = std::min(workHeight - 60, std::max(760, int(workHeight * 0.70)));

        GLFWwindow* window = glfwCreateWindow(
            width, height, is_english ? "Edge Matching" : (const char*)u8"边缘形状匹配", nullptr, nullptr);
        if (!window) {
            glfwTerminate();
            throw std::runtime_error("Cannot create an OpenGL 3.0 window");
        }
        glfwSetWindowPos(window, workX + (workWidth - width) / 2, workY + (workHeight - height) / 2);
        glfwSetWindowSizeLimits(window, 640, 480, GLFW_DONT_CARE, GLFW_DONT_CARE);
        glfwMakeContextCurrent(window);
        glfwSwapInterval(1);

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        auto& io = ImGui::GetIO();
        ImFontConfig font_cfg;
        font_cfg.OversampleH = 1;
        font_cfg.OversampleV = 1;
        font_cfg.PixelSnapH = true;
        const char* font_paths[] = {
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "C:\\Windows\\Fonts\\msyh.ttc",
            "C:\\Windows\\Fonts\\simsun.ttc",
            "C:\\Windows\\Fonts\\simhei.ttf"
        };
        ImFont* loaded_font = nullptr;
        for (auto p : font_paths) {
            struct stat st{};
            if (stat(p, &st) == 0) {
                loaded_font = io.Fonts->AddFontFromFileTTF(
                    p, 16.0f, &font_cfg, io.Fonts->GetGlyphRangesChineseFull());
                if (loaded_font) break;
            }
        }
        if (!loaded_font) {
            ImFontConfig def_cfg;
            def_cfg.SizePixels = 16.f;
            io.Fonts->AddFontDefault(&def_cfg);
        }
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.IniFilename = nullptr;

        ImGui::StyleColorsLight();
        auto& style = ImGui::GetStyle();
        style.WindowRounding = 0;
        style.ChildRounding = 0;
        style.FrameRounding = 0;
        style.FrameBorderSize = 1;
        style.FramePadding = ImVec2(6, 4);
        style.ItemSpacing = ImVec2(6, 5);
        style.Colors[ImGuiCol_WindowBg] = ImVec4(.91f, .905f, .886f, 1);
        style.Colors[ImGuiCol_ChildBg] = style.Colors[ImGuiCol_WindowBg];
        style.Colors[ImGuiCol_Button] = ImVec4(.91f, .90f, .87f, 1);
        style.Colors[ImGuiCol_ButtonHovered] = ImVec4(.80f, .91f, .72f, 1);
        style.Colors[ImGuiCol_FrameBg] = ImVec4(1, 1, 1, 1);
        style.Colors[ImGuiCol_Border] = ImVec4(.58f, .58f, .58f, 1);
        style.Colors[ImGuiCol_Separator] = ImVec4(.38f, .48f, .64f, 1);

        ImGui_ImplGlfw_InitForOpenGL(window, true);
        ImGui_ImplOpenGL3_Init("#version 130");

        {
            Client client;
            client.window = window;
            client.is_english = is_english;
            client.threads = threads;
            if (page_req >= 0) client.selectPage(page_req);

            if (!test_pair.empty()) {
                auto parts = splitString(test_pair, ';');
                if (parts.size() >= 2) {
                    client.loadTemplateImage(parts[0]);
                    client.create();
                    client.loadSourceImage(parts[1]);
                    client.match();
                    client.selectPage(1);
                    if (parts.size() >= 3 && !parts[2].empty()) client.save(parts[2], "");
                }
            }

            int frames = 0;
            while (!glfwWindowShouldClose(window)) {
                glfwPollEvents();
                ImGui_ImplOpenGL3_NewFrame();
                ImGui_ImplGlfw_NewFrame();
                ImGui::NewFrame();
                client.draw();
                ImGui::Render();

                int fbW = 0, fbH = 0;
                glfwGetFramebufferSize(window, &fbW, &fbH);
                glViewport(0, 0, fbW, fbH);
                glClearColor(.91f, .905f, .886f, 1.f);
                glClear(GL_COLOR_BUFFER_BIT);
                ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

                if (!screenshot.empty() && frames >= 2) {
                    cv::Mat rgb(fbH, fbW, CV_8UC3), flipped;
                    glPixelStorei(GL_PACK_ALIGNMENT, 1);
                    glReadPixels(0, 0, fbW, fbH, GL_RGB, GL_UNSIGNED_BYTE, rgb.data);
                    cv::flip(rgb, flipped, 0);
                    cv::cvtColor(flipped, flipped, cv::COLOR_RGB2BGR);
                    cv::imwrite(screenshot, flipped);
                    screenshot.clear();
                }

                glfwSwapBuffers(window);
                ++frames;
                if (max_frames > 0 && frames >= max_frames) break;
            }
        }

        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        glfwDestroyWindow(window);
        glfwTerminate();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
